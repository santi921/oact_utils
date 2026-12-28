"""Workflow manager for high-throughput architector calculations.

This module provides utilities to manage large-scale architector job campaigns:
- Track job status (ready, running, completed, failed)
- Generate HPC job submission scripts
- Update status based on output file checks
- Dashboard reporting
"""

from __future__ import annotations

import random
import re
import sqlite3
import time
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TypedDict

import pandas as pd

from ..utils.architector import create_workflow_db, parse_xyz_elements


class JobStatus(str, Enum):
    """Status values for jobs in the workflow."""

    TO_RUN = "to_run"  # Job is ready to be submitted
    READY = "ready"  # Job is queued and ready to run (legacy, use TO_RUN)
    RUNNING = "running"  # Job has been submitted and is running
    COMPLETED = "completed"  # Job finished successfully
    FAILED = "failed"  # Job failed or crashed
    TIMEOUT = "timeout"  # Job timed out without completing


class StatusGroupUpdate(TypedDict, total=False):
    """Typed payload for `update_status_bulk_multi(additional=[...])`.

    `job_ids` and `new_status` are logically required; the rest are optional.
    `total=False` keeps the dict-literal call sites ergonomic while letting
    static analysis catch typos in the key names.
    """

    job_ids: list[int]
    new_status: JobStatus
    error_message: str
    increment_fail_count: bool
    only_if_status: JobStatus


# Per-job quality scalars extracted from the ORCA output and the qtaim
# generator cache. Measurements only: the pass/fail rules live in
# census.quality_filter and run at display time, so changing a threshold never
# leaves stale verdicts in the table.
_QUALITY_COLUMNS = (
    "force_max",
    "num_electrons_scf",
    "s_squared",
    "n_alpha",
    "n_beta",
    "homo_lumo_gap_alpha",
    "homo_lumo_gap_beta",
    "exchange_deviation",
    "orca_parser_version",
)

# Pre-optimization (g-xTB / MLIP) outcome, read from preopt_status.json by
# core.preopt._common.preopt_db_fields. Present only for jobs that ran with --preopt.
_PREOPT_COLUMNS = (
    "preopt_method",
    "preopt_converged",
    "preopt_fmax",
    "preopt_energy_ev",
    "preopt_rmsd",
    "preopt_seconds",
)

# Every column a job-metrics writer may set. update_job_metrics_bulk and
# submit_jobs._write_job_update both iterate this one tuple, so a column added
# here reaches both writers; two hand-kept lists is how generator_data was once
# silently dropped from Parsl-mode writes.
_METRIC_COLUMNS = (
    "job_dir",
    "max_forces",
    "scf_steps",
    "final_energy",
    "error_message",
    "wall_time",
    "n_cores",
    "generator_data",
    "n_basis",
    "engine",
    *_QUALITY_COLUMNS,
    *_PREOPT_COLUMNS,
)


@dataclass
class JobRecord:
    """Represents a single job in the workflow."""

    id: int
    orig_index: int
    elements: str
    natoms: int
    status: JobStatus
    charge: int | None = None
    spin: int | None = None
    geometry: str | None = None
    job_dir: str | None = None
    max_forces: float | None = None
    scf_steps: int | None = None
    final_energy: float | None = None
    error_message: str | None = None
    fail_count: int = 0
    wall_time: float | None = None
    n_cores: int | None = None
    optimizer: str | None = None
    worker_id: str | None = None
    generator_data: str | None = None
    n_basis: int | None = None
    engine: str | None = None


class ArchitectorWorkflow:
    """Manage high-throughput architector calculation workflows.

    This class provides methods to:
    - Initialize workflows from architector CSV files
    - Track job statuses in a SQLite database
    - Generate HPC submission scripts
    - Update statuses based on output files
    - Generate dashboard reports
    """

    def __init__(
        self,
        db_path: str | Path,
        timeout: float = 5.0,
        max_retries: int = 5,
        retry_delay_cap: float = 5.0,
    ):
        """Initialize workflow manager with existing database.

        Args:
            db_path: Path to the SQLite database file.
            timeout: SQLite busy-wait timeout in seconds per lock attempt.
                Kept short so the retry loop can fail fast for interactive
                use. Parsl coordinators should pass a higher value.
            max_retries: Maximum number of retries for lock/busy errors.
                Higher values improve resilience on contended parallel
                filesystems (Lustre). Default 5 is fine for interactive
                use; Parsl coordinators should pass 10+.
            retry_delay_cap: Maximum sleep between retries in seconds.
                Default 5.0 for interactive; Parsl coordinators should
                pass 10.0 for longer contention windows.
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {db_path}")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay_cap = retry_delay_cap
        self.conn = self._get_connection()
        self._ensure_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with DELETE journal mode.

        Always uses DELETE journal mode because WAL requires shared-memory
        locking that fails on network filesystems (Lustre, GPFS, NFS).
        A crashed WAL process leaves stale -wal/-shm files that poison
        every subsequent connection on these filesystems.

        Uses sqlite3.Row as the row factory so columns can be accessed by
        name instead of positional index. This eliminates fragile positional
        indexing that breaks when columns are added via ALTER TABLE.
        """
        # Check for stale WAL files BEFORE connecting, because SQLite's
        # WAL recovery (triggered on connect) may delete them automatically.
        wal_path = Path(str(self.db_path) + "-wal")
        shm_path = Path(str(self.db_path) + "-shm")
        has_stale_wal = wal_path.exists() or shm_path.exists()

        # Retry the connection + journal_mode PRAGMA together.  On Lustre with
        # 50+ processes starting simultaneously, the PRAGMA journal_mode=DELETE
        # requires a brief write lock and can fail with SQLITE_BUSY even though
        # sqlite3.connect() itself succeeded.  The connection-level busy timeout
        # does not cover the period before the first execute, so we retry the
        # whole setup with exponential backoff.
        #
        # Optimization: `PRAGMA journal_mode=DELETE` acquires a reserved/exclusive
        # lock even when the DB is already in DELETE mode, which contends with
        # active writers (e.g. Parsl workers).  Read the current mode first with
        # a read-only PRAGMA and skip the write when already correct.
        conn: sqlite3.Connection | None = None
        for attempt in range(10):
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=self.timeout)
                conn.row_factory = sqlite3.Row
                current = conn.execute("PRAGMA journal_mode").fetchone()
                current_mode = current[0].lower() if current else ""
                if current_mode != "delete":
                    row = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
                    if row and row[0].lower() != "delete":
                        warnings.warn(
                            f"Failed to switch {self.db_path} to DELETE journal mode "
                            f"(current mode: {row[0]}). Another process may hold "
                            "the database open in WAL mode.",
                            stacklevel=2,
                        )
                break
            except sqlite3.OperationalError as e:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                if "lock" in str(e).lower() or "busy" in str(e).lower():
                    if attempt < 9:
                        delay = min(0.5 * (2**attempt), 30.0)
                        jitter = random.uniform(0, delay * 0.2)
                        time.sleep(delay + jitter)
                        continue
                raise
        assert conn is not None  # loop always breaks or raises

        if has_stale_wal:
            warnings.warn(
                f"Stale WAL files detected next to {self.db_path}. "
                "They were likely left by a prior run that used WAL mode. "
                "SQLite may have recovered them automatically.",
                stacklevel=2,
            )
        return conn

    def _ensure_schema(self) -> None:
        """Auto-migrate schema by adding missing columns.

        Adds columns that may not exist in older databases:
        - ``optimizer`` TEXT (added in v1)
        - ``worker_id`` TEXT (added in v2 -- scheduler job ID for crash recovery)
        - ``n_basis`` INTEGER (basis-function count; backfill with
          ``dashboard.py --backfill-basis``)

        Also migrates legacy ``ready`` status values to ``to_run``.

        Safe under concurrent access: catches the duplicate column error
        that arises when another process adds the column between our
        PRAGMA check and the ALTER TABLE statement.
        """
        cur = self._execute_with_retry("PRAGMA table_info(structures)")
        existing_cols = {row[1] for row in cur.fetchall()}
        if not existing_cols:
            raise RuntimeError(
                f"Database at {self.db_path} has no 'structures' table. "
                "It may be empty or corrupted. Recreate it with "
                "create_workflow_db()."
            )

        # Add missing columns (each wrapped individually for concurrent safety)
        migrations = {
            "optimizer": "ALTER TABLE structures ADD COLUMN optimizer TEXT DEFAULT NULL",
            "worker_id": "ALTER TABLE structures ADD COLUMN worker_id TEXT DEFAULT NULL",
            "generator_data": "ALTER TABLE structures ADD COLUMN generator_data TEXT DEFAULT NULL",
            "n_basis": "ALTER TABLE structures ADD COLUMN n_basis INTEGER DEFAULT NULL",
            # Quality scalars. Measurements, not verdicts: the pass/fail rules
            # live in census.quality_filter and are applied at display time, so
            # a rule change never leaves stale judgements in the table.
            "force_max": "ALTER TABLE structures ADD COLUMN force_max REAL DEFAULT NULL",
            "num_electrons_scf": "ALTER TABLE structures ADD COLUMN num_electrons_scf INTEGER DEFAULT NULL",
            "s_squared": "ALTER TABLE structures ADD COLUMN s_squared REAL DEFAULT NULL",
            "n_alpha": "ALTER TABLE structures ADD COLUMN n_alpha REAL DEFAULT NULL",
            "n_beta": "ALTER TABLE structures ADD COLUMN n_beta REAL DEFAULT NULL",
            "homo_lumo_gap_alpha": "ALTER TABLE structures ADD COLUMN homo_lumo_gap_alpha REAL DEFAULT NULL",
            "homo_lumo_gap_beta": "ALTER TABLE structures ADD COLUMN homo_lumo_gap_beta REAL DEFAULT NULL",
            "exchange_deviation": "ALTER TABLE structures ADD COLUMN exchange_deviation INTEGER DEFAULT NULL",
            "orca_parser_version": "ALTER TABLE structures ADD COLUMN orca_parser_version INTEGER DEFAULT NULL",
            # Pre-optimization outcome (eV, eV/Angstrom, Angstrom, s)
            "preopt_method": "ALTER TABLE structures ADD COLUMN preopt_method TEXT DEFAULT NULL",
            "preopt_converged": "ALTER TABLE structures ADD COLUMN preopt_converged INTEGER DEFAULT NULL",
            "preopt_fmax": "ALTER TABLE structures ADD COLUMN preopt_fmax REAL DEFAULT NULL",
            "preopt_energy_ev": "ALTER TABLE structures ADD COLUMN preopt_energy_ev REAL DEFAULT NULL",
            "preopt_rmsd": "ALTER TABLE structures ADD COLUMN preopt_rmsd REAL DEFAULT NULL",
            "preopt_seconds": "ALTER TABLE structures ADD COLUMN preopt_seconds REAL DEFAULT NULL",
            # Calculation engine that produced the row: NULL means ORCA, "xtb" for --engine xtb.
            "engine": "ALTER TABLE structures ADD COLUMN engine TEXT DEFAULT NULL",
        }
        for col_name, alter_sql in migrations.items():
            if col_name not in existing_cols:
                try:
                    self._execute_with_retry(alter_sql)
                    self._commit_with_retry()
                except sqlite3.OperationalError as e:
                    if "duplicate column name" in str(e).lower():
                        # Another process already added the column. End the open
                        # BEGIN IMMEDIATE or this connection keeps the write lock.
                        self.conn.rollback()
                    else:
                        raise

        # Migrate legacy "ready" status to "to_run" (idempotent).
        # Guard with a read-only count check so mature databases skip the write
        # entirely -- avoids 50+ simultaneous write-lock acquisitions at startup
        # when many Parsl workers open the DB at the same time on Lustre.
        cur = self._execute_with_retry(
            "SELECT COUNT(*) FROM structures WHERE status = ?",
            (JobStatus.READY.value,),
        )
        if cur.fetchone()[0] > 0:
            self._execute_with_retry(
                "UPDATE structures SET status = ? WHERE status = ?",
                (JobStatus.TO_RUN.value, JobStatus.READY.value),
            )
            self._commit_with_retry()

    @staticmethod
    def _is_retryable(e: sqlite3.OperationalError) -> bool:
        """Check if an OperationalError is a transient lock/busy error."""
        msg = str(e).lower()
        return any(token in msg for token in ("lock", "busy"))

    def _lock_error(
        self,
        e: sqlite3.OperationalError,
        waited: float,
        op: str,
        attempts: int,
    ) -> sqlite3.OperationalError:
        """Wrap a lock/busy error that survived the full retry budget.

        A ``lock``/``busy`` error that persists across every retry is not
        transient contention -- another process is holding the database open.
        On a parallel filesystem (Lustre/GPFS) that holder can live on a
        DIFFERENT node, where ``fuser``/``lsof`` on the local node cannot see
        it, and a reader's SHARED lock alone blocks a writer's EXCLUSIVE
        commit even while ``BEGIN IMMEDIATE`` still succeeds. The bare
        "database is locked" gives no hint of any of this, so name the likely
        cause and the fix.

        Returns an ``OperationalError`` (same type, so existing
        ``except sqlite3.OperationalError`` handlers still catch it) whose
        message keeps the original error text as a prefix (substring checks
        for "locked" still match). Raise it with ``raise ... from e``.
        """
        return sqlite3.OperationalError(
            f"{e}: {op} on {self.db_path} stayed lock-blocked for "
            f"{waited:.1f}s across {attempts} attempts -- not transient "
            "contention. Another process is holding the database open "
            "(commonly a dashboard or notebook still connected to the live "
            "DB, possibly on ANOTHER node; fuser/lsof only show local "
            "holders). Close that reader, or give the coordinator a fresh "
            "inode: cp DB DB.fresh && mv DB DB.locked_old && mv DB.fresh DB. "
            "Keep long-lived readers off the live campaign DB."
        )

    def _execute_with_retry(
        self,
        query: str,
        params: tuple | list = (),
        max_retries: int | None = None,
        many: bool = False,
    ) -> sqlite3.Cursor:
        """Execute a query with retry logic for handling database locks.

        Uses exponential backoff with jitter to handle concurrent access
        during long-running Parsl workflows. For write statements (INSERT,
        UPDATE, DELETE), uses BEGIN IMMEDIATE to acquire the write lock
        early and avoid late SQLITE_BUSY errors at commit time.

        Args:
            query: SQL query string.
            params: Query parameters, or a sequence of parameter tuples when
                ``many`` is set.
            max_retries: Maximum number of retries. Defaults to
                ``self.max_retries``.
            many: Run the statement once per parameter tuple via
                ``executemany`` instead of a single ``execute``.

        Returns:
            Cursor after execution.
        """
        if max_retries is None:
            max_retries = self.max_retries
        is_write = (
            query.lstrip()
            .upper()
            .startswith(("INSERT", "UPDATE", "DELETE", "REPLACE", "ALTER"))
        )
        start = time.monotonic()
        for attempt in range(max_retries):
            try:
                cur = self.conn.cursor()
                if is_write and not self.conn.in_transaction:
                    cur.execute("BEGIN IMMEDIATE")
                if many:
                    cur.executemany(query, params)
                else:
                    cur.execute(query, params)
                return cur
            except sqlite3.OperationalError as e:
                if self._is_retryable(e) and attempt < max_retries - 1:
                    # Roll back any half-started transaction before retrying
                    try:
                        self.conn.rollback()
                    except Exception:
                        pass
                    delay = min(0.1 * (2**attempt), self.retry_delay_cap)
                    jitter = random.uniform(0, delay * 0.2)
                    time.sleep(delay + jitter)
                    continue
                if self._is_retryable(e):
                    raise self._lock_error(
                        e, time.monotonic() - start, "write", max_retries
                    ) from e
                raise

    def _commit_with_retry(self, max_retries: int | None = None):
        """Commit with retry logic for handling database locks.

        The conn.commit() call can also raise 'database is locked' when
        another process holds the write lock (e.g. Parsl workers updating
        job statuses concurrently).

        Args:
            max_retries: Maximum number of retries. Defaults to
                ``self.max_retries``.
        """
        if max_retries is None:
            max_retries = self.max_retries
        start = time.monotonic()
        for attempt in range(max_retries):
            try:
                self.conn.commit()
                return
            except sqlite3.OperationalError as e:
                if self._is_retryable(e) and attempt < max_retries - 1:
                    delay = min(0.1 * (2**attempt), self.retry_delay_cap)
                    jitter = random.uniform(0, delay * 0.2)
                    time.sleep(delay + jitter)
                    continue
                if self._is_retryable(e):
                    raise self._lock_error(
                        e, time.monotonic() - start, "commit", max_retries
                    ) from e
                raise

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()

    # Columns to select by default (excludes the heavy 'geometry' column).
    _LIGHT_COLS = (
        "id, orig_index, elements, natoms, status, charge, spin, "
        "job_dir, max_forces, scf_steps, final_energy, error_message, "
        "fail_count, wall_time, n_cores, optimizer, worker_id, n_basis, engine"
    )

    @staticmethod
    def _row_to_record(r: sqlite3.Row) -> JobRecord:
        """Convert a sqlite3.Row to a JobRecord.

        Uses column-name access so the code is independent of column
        ordering. Columns added via ALTER TABLE (which appends to the
        end) work without any positional adjustments.

        Args:
            r: sqlite3.Row from cursor with row_factory=sqlite3.Row.
        """
        keys = r.keys()
        return JobRecord(
            id=r["id"],
            orig_index=r["orig_index"],
            elements=r["elements"],
            natoms=r["natoms"],
            status=JobStatus(r["status"]),
            charge=r["charge"],
            spin=r["spin"],
            geometry=r["geometry"] if "geometry" in keys else None,
            job_dir=r["job_dir"],
            max_forces=r["max_forces"],
            scf_steps=r["scf_steps"],
            final_energy=r["final_energy"],
            error_message=r["error_message"],
            fail_count=r["fail_count"] if r["fail_count"] is not None else 0,
            wall_time=r["wall_time"] if "wall_time" in keys else None,
            n_cores=r["n_cores"] if "n_cores" in keys else None,
            optimizer=r["optimizer"] if "optimizer" in keys else None,
            worker_id=r["worker_id"] if "worker_id" in keys else None,
            generator_data=r["generator_data"] if "generator_data" in keys else None,
            n_basis=r["n_basis"] if "n_basis" in keys else None,
            engine=r["engine"] if "engine" in keys else None,
        )

    def get_jobs_by_status(
        self,
        status: JobStatus | list[JobStatus] | None = None,
        limit: int | None = None,
        include_geometry: bool = False,
    ) -> list[JobRecord]:
        """Retrieve jobs filtered by status.

        Args:
            status: Single status, list of statuses, or None for all jobs.
            limit: If set, return at most this many rows (SQL LIMIT).
            include_geometry: If True, include the geometry column (large).
                Defaults to False for performance.

        Returns:
            List of JobRecord objects matching the filter.
        """
        cols = "*" if include_geometry else self._LIGHT_COLS
        suffix = f" LIMIT {int(limit)}" if limit is not None else ""

        if status is None:
            query = f"SELECT {cols} FROM structures{suffix}"
            cur = self._execute_with_retry(query)
        elif isinstance(status, list):
            placeholders = ",".join("?" * len(status))
            query = f"SELECT {cols} FROM structures WHERE status IN ({placeholders}){suffix}"
            cur = self._execute_with_retry(query, tuple(s.value for s in status))
        else:
            query = f"SELECT {cols} FROM structures WHERE status = ?{suffix}"
            cur = self._execute_with_retry(query, (status.value,))

        rows = cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    _SENTINEL = object()  # distinguishes "not passed" from None

    def update_status(
        self,
        job_id: int,
        new_status: JobStatus,
        error_message: str | None = None,
        increment_fail_count: bool = False,
        worker_id: object = _SENTINEL,
        only_if_status: JobStatus | None = None,
    ):
        """Update the status of a single job.

        Args:
            job_id: Database ID of the job.
            new_status: New status value.
            error_message: Optional error message.
            increment_fail_count: If True, atomically increment fail_count by 1.
            worker_id: If provided, set worker_id to this value. Pass None to
                clear it. Omit (default sentinel) to leave it unchanged.
            only_if_status: If provided, only update when the job is currently
                in this status.
        """
        set_clauses = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        values: list = [new_status.value]

        if error_message is not None:
            set_clauses.append("error_message = ?")
            values.append(error_message)

        if increment_fail_count:
            set_clauses.append("fail_count = COALESCE(fail_count, 0) + 1")

        if worker_id is not self._SENTINEL:
            set_clauses.append("worker_id = ?")
            values.append(worker_id)

        query = f"UPDATE structures SET {', '.join(set_clauses)} WHERE id = ?"
        values.append(job_id)
        if only_if_status is not None:
            query += " AND status = ?"
            values.append(only_if_status.value)
        self._execute_with_retry(query, tuple(values))
        self._commit_with_retry()

    def update_job_metrics(
        self,
        job_id: int,
        job_dir: str | None = None,
        max_forces: float | None = None,
        scf_steps: int | None = None,
        final_energy: float | None = None,
        error_message: str | None = None,
        wall_time: float | None = None,
        n_cores: int | None = None,
        generator_data: str | None = None,
        n_basis: int | None = None,
        **quality: float | int | bool | None,
    ):
        """Update job metrics (forces, SCF steps, etc).

        Args:
            job_id: Database ID of the job.
            job_dir: Path to job directory.
            max_forces: Maximum force value from optimization.
            scf_steps: Number of SCF steps taken.
            final_energy: Final energy in Hartree.
            error_message: Error message if job failed.
            wall_time: Total wall time in seconds.
            n_cores: Number of CPU cores used.
            generator_data: JSON string from qtaim_generator parse_orca_output.
            n_basis: Number of basis functions for the structure.
            **quality: Any column in ``_QUALITY_COLUMNS``. An unknown keyword
                raises, so a typo cannot silently drop a metric.
        """
        unknown = set(quality) - set(_QUALITY_COLUMNS)
        if unknown:
            raise TypeError(
                f"update_job_metrics got unexpected keyword(s): {sorted(unknown)}"
            )
        updates: list[str] = []
        # Mixed str/int/float column values bound as SQL parameters.
        values: list[object] = []

        if job_dir is not None:
            updates.append("job_dir = ?")
            values.append(job_dir)
        if max_forces is not None:
            updates.append("max_forces = ?")
            values.append(max_forces)
        if scf_steps is not None:
            updates.append("scf_steps = ?")
            values.append(scf_steps)
        if final_energy is not None:
            updates.append("final_energy = ?")
            values.append(final_energy)
        if error_message is not None:
            updates.append("error_message = ?")
            values.append(error_message)
        if wall_time is not None:
            updates.append("wall_time = ?")
            values.append(wall_time)
        if n_cores is not None:
            updates.append("n_cores = ?")
            values.append(n_cores)
        if generator_data is not None:
            updates.append("generator_data = ?")
            values.append(generator_data)
        if n_basis is not None:
            updates.append("n_basis = ?")
            values.append(n_basis)
        for col in _QUALITY_COLUMNS:
            if quality.get(col) is not None:
                updates.append(f"{col} = ?")
                values.append(quality[col])

        if updates:
            updates.append("updated_at = CURRENT_TIMESTAMP")
            query = f"UPDATE structures SET {', '.join(updates)} WHERE id = ?"
            values.append(job_id)
            self._execute_with_retry(query, tuple(values))
            self._commit_with_retry()

    def update_job_metrics_bulk(self, metrics_list: list[dict]):
        """Update metrics for multiple jobs in a single transaction.

        Each dict in metrics_list must have a 'job_id' key and may have:
        job_dir, max_forces, scf_steps, final_energy, error_message,
        wall_time, n_cores, generator_data, n_basis, and any of the quality
        scalars in ``_QUALITY_COLUMNS``.

        Every write also stamps ``updated_at``. To set derived metadata on
        finished jobs without disturbing their completion timestamps, use a
        dedicated setter such as ``set_basis_counts``.

        Args:
            metrics_list: List of dicts with job_id and metric values.
        """
        if not metrics_list:
            return

        for metrics in metrics_list:
            updates = []
            values = []
            job_id = metrics["job_id"]

            for col in _METRIC_COLUMNS:
                if metrics.get(col) is not None:
                    updates.append(f"{col} = ?")
                    values.append(metrics[col])

            if updates:
                updates.append("updated_at = CURRENT_TIMESTAMP")
                query = f"UPDATE structures SET {', '.join(updates)} WHERE id = ?"
                values.append(job_id)
                self._execute_with_retry(query, tuple(values))

        self._commit_with_retry()

    def update_status_bulk(
        self,
        job_ids: list[int],
        new_status: JobStatus,
        increment_fail_count: bool = False,
        error_message: str | None = None,
        worker_id: object = _SENTINEL,
        only_if_status: JobStatus | None = None,
        only_if_worker_ids: list[str] | None = None,
    ):
        """Update status for multiple jobs at once.

        Args:
            job_ids: List of database IDs.
            new_status: New status to set for all jobs.
            increment_fail_count: If True, atomically increment fail_count by 1.
            error_message: If provided, set error_message for all jobs.
            worker_id: If provided, set worker_id for all jobs. Pass None to
                clear it. Omit (default sentinel) to leave unchanged.
            only_if_status: If provided, only update jobs currently in this
                status. Use this when claiming jobs to prevent two concurrent
                workers from double-assigning the same job.
            only_if_worker_ids: If provided, only update jobs currently owned by
                one of these scheduler jobs, so a row that another coordinator
                has since claimed is left alone.
        """
        if not job_ids:
            return

        set_clauses = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        params: list = [new_status.value]

        if increment_fail_count:
            set_clauses.append("fail_count = COALESCE(fail_count, 0) + 1")

        if error_message is not None:
            set_clauses.append("error_message = ?")
            params.append(error_message)

        if worker_id is not self._SENTINEL:
            set_clauses.append("worker_id = ?")
            params.append(worker_id)

        placeholders = ",".join("?" * len(job_ids))
        where = f"id IN ({placeholders})"
        if only_if_status is not None:
            where += " AND status = ?"
        query = f"UPDATE structures SET {', '.join(set_clauses)} WHERE {where}"
        extra: list = [only_if_status.value] if only_if_status is not None else []
        if only_if_worker_ids is not None:
            query += f" AND worker_id IN ({','.join('?' * len(only_if_worker_ids))})"
            extra += only_if_worker_ids
        self._execute_with_retry(query, tuple(params + job_ids + extra))
        self._commit_with_retry()

    def update_status_bulk_multi(
        self,
        status_groups: dict[JobStatus, list[int]],
        additional: list[StatusGroupUpdate] | None = None,
    ):
        """Update multiple status groups in a single transaction.

        This minimises commit() calls (one instead of per-group), which is
        critical when another process (e.g. Parsl) is concurrently writing
        to the same database on a parallel filesystem.

        Args:
            status_groups: Mapping of new_status -> list of job IDs. Each
                group writes only status + updated_at (no error_message,
                no fail_count bump).
            additional: Optional list of StatusGroupUpdate entries folded
                into the same transaction. Useful for writes that need
                error_message, fail_count increment, or only_if_status CAS.
        """
        if not status_groups and not additional:
            return

        for new_status, job_ids in status_groups.items():
            if not job_ids:
                continue
            placeholders = ",".join("?" * len(job_ids))
            query = f"UPDATE structures SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id IN ({placeholders})"
            self._execute_with_retry(query, tuple([new_status.value] + job_ids))

        for extra in additional or ():
            extra_job_ids = extra["job_ids"]
            if not extra_job_ids:
                continue
            extra_status = extra["new_status"]
            set_clauses = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
            params: list = [extra_status.value]
            if extra.get("increment_fail_count"):
                set_clauses.append("fail_count = COALESCE(fail_count, 0) + 1")
            error_message = extra.get("error_message")
            if error_message is not None:
                set_clauses.append("error_message = ?")
                params.append(error_message)
            placeholders = ",".join("?" * len(extra_job_ids))
            where = f"id IN ({placeholders})"
            only_if = extra.get("only_if_status")
            extra_params: list = list(extra_job_ids)
            if only_if is not None:
                where += " AND status = ?"
                extra_params.append(only_if.value)
            query = f"UPDATE structures SET {', '.join(set_clauses)} WHERE {where}"
            self._execute_with_retry(query, tuple(params + extra_params))

        self._commit_with_retry()

    def count_by_status(self) -> dict[JobStatus, int]:
        """Count jobs grouped by status.

        Returns:
            Dictionary mapping status to count.
        """
        query = "SELECT status, COUNT(*) FROM structures GROUP BY status"
        cur = self._execute_with_retry(query)
        rows = cur.fetchall()
        return {JobStatus(status): count for status, count in rows}

    def count_by_size_bins(
        self, bin_width: int = 20
    ) -> dict[int | None, dict[JobStatus, int]]:
        """Count jobs grouped by atom-count bin and status.

        Bins are half-open intervals ``[k * bin_width, (k + 1) * bin_width)``
        keyed by the integer bin index ``k`` (so key ``0`` covers
        ``0..bin_width-1`` atoms, key ``1`` covers ``bin_width..2*bin_width-1``,
        and so on). Rows with NULL ``natoms`` are collected under the ``None``
        key. Counting is done in a single ``GROUP BY`` query to avoid per-bin
        round-trips on Lustre/GPFS.

        Args:
            bin_width: Width of each atom-count bin (default 20).

        Returns:
            Mapping of bin index (or ``None`` for unknown size) to a
            ``{JobStatus: count}`` dict. Only nonzero (bin, status) pairs are
            present.

        Raises:
            ValueError: If ``bin_width`` is not a positive integer.
        """
        if bin_width <= 0:
            raise ValueError(f"bin_width must be positive, got {bin_width}")

        query = (
            "SELECT CASE WHEN natoms IS NULL THEN NULL ELSE natoms / ? END "
            "AS bin_idx, status, COUNT(*) "
            "FROM structures GROUP BY bin_idx, status"
        )
        cur = self._execute_with_retry(query, (bin_width,))
        result: dict[int | None, dict[JobStatus, int]] = {}
        for bin_idx, status, count in cur.fetchall():
            key = int(bin_idx) if bin_idx is not None else None
            result.setdefault(key, {})[JobStatus(status)] = count
        return result

    def set_basis_counts(self, counts: list[tuple[int, int]]) -> None:
        """Set ``n_basis`` for many jobs in one statement.

        Deliberately does NOT touch ``updated_at``, unlike
        ``update_job_metrics_bulk``. ``n_basis`` is derived metadata (a pure
        function of ``elements``), not job progress, and a backfill sweeps
        every row including long-finished ones. Stamping ``updated_at`` there
        would overwrite completion timestamps that ``iter_terminal_history``
        feeds to the W&B campaign curves, collapsing the whole history onto
        the backfill instant -- irreversibly.

        Args:
            counts: ``(job_id, n_basis)`` pairs.
        """
        if not counts:
            return
        self._execute_with_retry(
            "UPDATE structures SET n_basis = ? WHERE id = ?",
            [(n_basis, job_id) for job_id, n_basis in counts],
            many=True,
        )
        self._commit_with_retry()

    def count_by_basis_bins(self, bin_width: int = 200) -> dict[int | None, int]:
        """Count jobs grouped by basis-function-count bin.

        Bins are half-open intervals ``[k * bin_width, (k + 1) * bin_width)``
        keyed by the integer bin index ``k``. Rows with NULL ``n_basis`` are
        collected under the ``None`` key. Counting is done in a single
        ``GROUP BY`` query to avoid per-bin round-trips on Lustre/GPFS.

        Args:
            bin_width: Width of each basis-function bin (default 200).

        Returns:
            Mapping of bin index (or ``None`` for unknown) to job count.

        Raises:
            ValueError: If ``bin_width`` is not a positive integer.
        """
        if bin_width <= 0:
            raise ValueError(f"bin_width must be positive, got {bin_width}")

        query = (
            "SELECT CASE WHEN n_basis IS NULL THEN NULL ELSE n_basis / ? END "
            "AS bin_idx, COUNT(*) FROM structures GROUP BY bin_idx"
        )
        cur = self._execute_with_retry(query, (bin_width,))
        return {
            (int(bin_idx) if bin_idx is not None else None): count
            for bin_idx, count in cur.fetchall()
        }

    def get_basis_summary(self) -> dict[str, int | float | None]:
        """Summarize the basis-function distribution across the workflow.

        Feeds per-job memory sizing: ``get_mem_estimate()`` models total ORCA
        memory as ``a * n_basis**1.5 + b``, so ``max`` is what a worker must be
        sized for. ``total`` is the plain sum of the column, which is NOT a
        cost estimate -- cost is superlinear, so many small jobs and one huge
        job can sum alike while differing by orders of magnitude. Size off
        ``max`` and the distribution, not ``total``.

        Returns:
            Dict with ``n_rows``, ``n_null`` (rows lacking a count),
            ``min``/``max``/``mean``/``total``, and ``median``. All statistics
            except ``n_rows``/``n_null`` are None when no row has a count.
        """
        cur = self._execute_with_retry(
            "SELECT COUNT(*), SUM(n_basis IS NULL), MIN(n_basis), MAX(n_basis), "
            "AVG(n_basis), SUM(n_basis) FROM structures"
        )
        n_rows, n_null, lo, hi, mean, total = cur.fetchone()

        # SQLite has no median; take the middle row of the sorted non-NULL set.
        n_known = (n_rows or 0) - (n_null or 0)
        median = None
        if n_known:
            cur = self._execute_with_retry(
                "SELECT n_basis FROM structures WHERE n_basis IS NOT NULL "
                "ORDER BY n_basis LIMIT 1 OFFSET ?",
                (n_known // 2,),
            )
            row = cur.fetchone()
            median = row[0] if row else None

        return {
            "n_rows": n_rows or 0,
            "n_null": n_null or 0,
            "min": lo,
            "max": hi,
            "mean": mean,
            "median": median,
            "total": total,
        }

    def iter_terminal_history(self) -> list[tuple[str, str]]:
        """Return (status, updated_at_string) for terminal-state rows.

        Reads only rows whose current status is one of completed/failed/timeout
        and returns the raw ``updated_at`` SQL string sorted ascending. Callers
        parse the timestamp themselves (the workflow class is intentionally
        unaware of how callers want time formatted).

        Returns:
            List of ``(status_value, updated_at_string)`` pairs sorted by
            ``updated_at``. Rows with NULL ``updated_at`` are excluded by the
            SQL filter.
        """
        query = (
            "SELECT status, updated_at FROM structures "
            "WHERE status IN (?, ?, ?) AND updated_at IS NOT NULL "
            "ORDER BY updated_at ASC"
        )
        cur = self._execute_with_retry(
            query,
            (
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
                JobStatus.TIMEOUT.value,
            ),
        )
        return [(status, str(ts)) for status, ts in cur.fetchall()]

    def get_summary(self) -> pd.DataFrame:
        """Get summary statistics as a DataFrame.

        Returns:
            DataFrame with status counts and percentages.
        """
        counts = self.count_by_status()
        total = sum(counts.values())
        data = []
        for status in JobStatus:
            count = counts.get(status, 0)
            pct = 100 * count / total if total > 0 else 0
            data.append({"status": status.value, "count": count, "percent": pct})
        return pd.DataFrame(data)

    def mark_jobs_as_running(
        self, job_ids: list[int], worker_id: str | None = None
    ) -> list[int]:
        """Atomically claim TO_RUN jobs as RUNNING.

        Jobs another coordinator claimed first are left alone. Callers must only
        run the returned IDs, or two coordinators will run in one job directory.

        Args:
            job_ids: List of job database IDs.
            worker_id: Optional scheduler job ID to associate with these jobs
                (e.g., SLURM_JOB_ID or FLUX_JOB_ID). Used for crash recovery.

        Returns:
            The IDs this call claimed, in the order given.
        """
        if not job_ids:
            return []
        placeholders = ",".join("?" * len(job_ids))
        for attempt in range(self.max_retries):
            try:
                cur = self.conn.cursor()
                cur.execute("BEGIN IMMEDIATE")
                cur.execute(
                    f"SELECT id FROM structures WHERE id IN ({placeholders}) "
                    "AND status = ?",
                    (*job_ids, JobStatus.TO_RUN.value),
                )
                claimed = {row["id"] for row in cur.fetchall()}
                cur.execute(
                    "UPDATE structures SET status = ?, worker_id = ?, "
                    "updated_at = CURRENT_TIMESTAMP "
                    f"WHERE id IN ({placeholders}) AND status = ?",
                    (
                        JobStatus.RUNNING.value,
                        worker_id,
                        *job_ids,
                        JobStatus.TO_RUN.value,
                    ),
                )
                self.conn.commit()
                return [jid for jid in job_ids if jid in claimed]
            except sqlite3.OperationalError as e:
                self.conn.rollback()
                if not self._is_retryable(e) or attempt == self.max_retries - 1:
                    raise
                delay = min(0.1 * (2**attempt), self.retry_delay_cap)
                time.sleep(delay + random.uniform(0, delay * 0.2))
        return []

    def claim_jobs_for_submission(
        self,
        limit: int,
        worker_id: str | None = None,
        max_fail_count: int | None = None,
        randomize: bool = True,
    ) -> list[JobRecord]:
        """Atomically claim up to ``limit`` TO_RUN jobs for submission.

        The selected jobs are updated to ``RUNNING`` in the same transaction
        so a concurrent submitter cannot claim the same rows.

        Args:
            limit: Maximum number of jobs to claim.
            worker_id: Optional scheduler job ID to associate with the claim.
            max_fail_count: If provided, skip jobs with ``fail_count`` at or
                above this value.
            randomize: If True, sample jobs with ``ORDER BY RANDOM()``.

        Returns:
            Claimed jobs as ``JobRecord`` objects. The returned records have
            ``status=RUNNING`` and reflect the state after the claim.
        """
        if limit <= 0:
            return []

        order_by = "ORDER BY RANDOM()" if randomize else "ORDER BY id"
        params: list[object] = [JobStatus.TO_RUN.value]
        query = "SELECT * FROM structures WHERE status = ?"
        if max_fail_count is not None:
            query += " AND COALESCE(fail_count, 0) < ?"
            params.append(max_fail_count)
        query += f" {order_by} LIMIT ?"
        params.append(limit)

        for attempt in range(self.max_retries):
            try:
                cur = self.conn.cursor()
                cur.execute("BEGIN IMMEDIATE")
                cur.execute(query, tuple(params))
                rows = cur.fetchall()
                if not rows:
                    self.conn.rollback()
                    return []

                job_ids = [row["id"] for row in rows]
                placeholders = ",".join("?" * len(job_ids))
                update_query = (
                    "UPDATE structures SET status = ?, worker_id = ?, "
                    "updated_at = CURRENT_TIMESTAMP "
                    f"WHERE id IN ({placeholders}) AND status = ?"
                )
                cur.execute(
                    update_query,
                    tuple(
                        [JobStatus.RUNNING.value, worker_id]
                        + job_ids
                        + [JobStatus.TO_RUN.value]
                    ),
                )
                cur.execute(
                    f"SELECT * FROM structures WHERE id IN ({placeholders})",
                    tuple(job_ids),
                )
                claimed_rows = cur.fetchall()
                self.conn.commit()
                return [self._row_to_record(row) for row in claimed_rows]
            except sqlite3.OperationalError as e:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                if self._is_retryable(e) and attempt < self.max_retries - 1:
                    delay = min(0.1 * (2**attempt), self.retry_delay_cap)
                    jitter = random.uniform(0, delay * 0.2)
                    time.sleep(delay + jitter)
                    continue
                raise

    def reset_failed_jobs(
        self, max_fail_count: int | None = None, include_timeout: bool = False
    ):
        """Reset all failed jobs back to ready status for retry.

        ``fail_count`` was raised when the job failed, so it only changes here for
        a FAILED row that was never counted (0 becomes 1). A ``to_run`` row with
        ``fail_count > 0`` is how submission recognises a failed job to rerun.

        Args:
            max_fail_count: If specified, only reset jobs with fail_count < max_fail_count.
                Jobs that have already failed this many times will remain in FAILED status.
            include_timeout: If True, also reset TIMEOUT jobs along with FAILED jobs.
        """
        statuses_to_reset = [JobStatus.FAILED.value]
        if include_timeout:
            statuses_to_reset.append(JobStatus.TIMEOUT.value)

        placeholders = ",".join("?" * len(statuses_to_reset))

        if max_fail_count is not None:
            query = f"""
                UPDATE structures
                SET status = ?,
                    fail_count = CASE WHEN status = 'failed'
                        THEN MAX(COALESCE(fail_count, 0), 1) ELSE fail_count END,
                    error_message = NULL,
                    worker_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status IN ({placeholders}) AND COALESCE(fail_count, 0) < ?
            """
            self._execute_with_retry(
                query,
                tuple([JobStatus.TO_RUN.value] + statuses_to_reset + [max_fail_count]),
            )
        else:
            query = f"""
                UPDATE structures
                SET status = ?,
                    fail_count = CASE WHEN status = 'failed'
                        THEN MAX(COALESCE(fail_count, 0), 1) ELSE fail_count END,
                    error_message = NULL,
                    worker_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status IN ({placeholders})
            """
            self._execute_with_retry(
                query, tuple([JobStatus.TO_RUN.value] + statuses_to_reset)
            )
        self._commit_with_retry()

    def reset_timeout_jobs(self, max_fail_count: int | None = None):
        """Reset all timeout jobs back to ready status for retry.

        ``fail_count`` is unchanged: it was raised when the job timed out.

        Args:
            max_fail_count: If specified, only reset jobs with fail_count < max_fail_count.
                Jobs that have already timed out this many times will remain in TIMEOUT status.
        """
        if max_fail_count is not None:
            query = """
                UPDATE structures
                SET status = ?,
                    error_message = NULL,
                    worker_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status = ? AND COALESCE(fail_count, 0) < ?
            """
            self._execute_with_retry(
                query, (JobStatus.TO_RUN.value, JobStatus.TIMEOUT.value, max_fail_count)
            )
        else:
            query = """
                UPDATE structures
                SET status = ?,
                    error_message = NULL,
                    worker_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status = ?
            """
            self._execute_with_retry(
                query, (JobStatus.TO_RUN.value, JobStatus.TIMEOUT.value)
            )
        self._commit_with_retry()

    def make_jobs_failed_with_max_fail_count(self, max_fail_count: int):
        """Mark to_run/timeout jobs as failed once they reach the maximum fail count.

        Completed and running jobs are left alone.

        Args:
            max_fail_count: Maximum allowed fail count before marking as failed.
        """
        query = """
            UPDATE structures
            SET status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE COALESCE(fail_count, 0) >= ? AND status IN (?, ?)
        """
        self._execute_with_retry(
            query,
            (
                JobStatus.FAILED.value,
                max_fail_count,
                JobStatus.TO_RUN.value,
                JobStatus.TIMEOUT.value,
            ),
        )
        self._commit_with_retry()

    def get_jobs_by_fail_count(self, min_fail_count: int = 1) -> list[JobRecord]:
        """Get jobs that have failed at least min_fail_count times.

        Args:
            min_fail_count: Minimum number of failures (default: 1).

        Returns:
            List of JobRecord objects with fail_count >= min_fail_count.
        """
        query = f"SELECT {self._LIGHT_COLS} FROM structures WHERE COALESCE(fail_count, 0) >= ?"
        cur = self._execute_with_retry(query, (min_fail_count,))
        rows = cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_chronic_reset_counts(
        self, thresholds: tuple[int, int] = (5, 25)
    ) -> tuple[int, int]:
        """Return counts of to_run jobs exceeding each fail_count threshold.

        Uses a single conditional-aggregation query to avoid loading rows into
        memory. Safe on Lustre/GPFS (one round-trip, no fetchall).

        Args:
            thresholds: Pair of (low, high) fail_count thresholds.

        Returns:
            Tuple of (count_low, count_high).
        """
        low, high = thresholds
        query = """
            SELECT
                SUM(CASE WHEN status = 'to_run' AND COALESCE(fail_count, 0) >= ? THEN 1 ELSE 0 END),
                SUM(CASE WHEN status = 'to_run' AND COALESCE(fail_count, 0) >= ? THEN 1 ELSE 0 END)
            FROM structures
        """
        cur = self._execute_with_retry(query, (low, high))
        row = cur.fetchone()
        return (row[0] or 0, row[1] or 0)


def create_workflow(
    csv_path: str | Path,
    db_path: str | Path,
    geometry_column: str = "aligned_csd_core",
    charge_column: str | None = "charge",
    spin_column: str | None = "uhf",
    batch_size: int = 10000,
    extra_columns: dict[str, str] | None = None,
) -> tuple[Path, ArchitectorWorkflow]:
    """Initialize a new workflow from an architector CSV file.

    This function:
    1. Creates a SQLite database from the CSV
    2. Returns a workflow manager instance

    Args:
        csv_path: Path to architector CSV file.
        db_path: Path for the SQLite database.
        geometry_column: CSV column containing XYZ geometry strings.
        charge_column: CSV column containing molecular charges.
        spin_column: CSV column containing unpaired electrons.
        batch_size: Number of rows to process at a time.
        extra_columns: Dictionary mapping CSV column names to SQL types
            (e.g., {"metal": "TEXT", "ligand_count": "INTEGER"}).
            These columns will be added to the database and populated from the CSV.

    Returns:
        Tuple of (db_path, ArchitectorWorkflow instance).
    """
    db_path_ret = create_workflow_db(
        csv_path=csv_path,
        db_path=db_path,
        geometry_column=geometry_column,
        charge_column=charge_column,
        spin_column=spin_column,
        batch_size=batch_size,
        extra_columns=extra_columns,
    )

    workflow = ArchitectorWorkflow(db_path_ret)
    return db_path_ret, workflow


def create_split_workflows(
    csv_path: str | Path,
    db_dir: str | Path,
    db_name: str,
    split_names: list[str],
    fractions: list[float] | None = None,
    by_natoms: list[int] | None = None,
    by_column: str | None = None,
    by_values: list[str] | None = None,
    geometry_column: str = "aligned_csd_core",
    charge_column: str | None = "charge",
    spin_column: str | None = "uhf",
    batch_size: int = 10000,
    extra_columns: dict[str, str] | None = None,
    seed: int = 42,
) -> list[tuple[Path, ArchitectorWorkflow]]:
    """Create multiple workflow DBs from a single CSV by splitting rows across named shards.

    Reads the CSV once, assigns each row to a shard, then writes one fully-independent
    SQLite workflow DB per shard. Each child DB can be submitted to a different HPC
    cluster or handed to a collaborator.

    Args:
        csv_path: Path to the architector CSV file.
        db_dir: Directory where child DBs will be written.
        db_name: Base name for child DBs. Output files are named
            ``{db_dir}/{db_name}_{split_name}.db``.
        split_names: Names for each shard (e.g. ``["tuo", "dod"]``). Determines
            the number of shards.
        fractions: Per-shard fractions for random splitting (must sum to 1.0 and
            have the same length as ``split_names``). If neither ``fractions``,
            ``by_natoms``, nor ``by_column`` is given, rows are split equally at
            random.
        by_natoms: Atom-count boundaries for size-based splitting. Must have
            ``len(split_names) - 1`` values. Example: ``[60, 100]`` with
            ``split_names=["small","medium","large"]`` routes natoms < 60 to
            "small", 60-99 to "medium", and >= 100 to "large".
        by_column: CSV column name to split on (e.g. ``"metal"``). Must be used
            together with ``by_values``.
        by_values: Values for ``by_column`` routing. Must have
            ``len(split_names) - 1`` entries; rows not matching any value go to
            the last shard.
        geometry_column: CSV column containing XYZ geometry strings.
        charge_column: CSV column containing molecular charges.
        spin_column: CSV column containing spin multiplicity (2S+1).
        batch_size: Rows per batch when writing each child DB.
        extra_columns: Extra CSV columns to store in each DB, e.g.
            ``{"metal": "TEXT"}``.
        seed: Random seed for reproducible shuffling (used by random/weighted
            split strategies).

    Returns:
        List of ``(db_path, ArchitectorWorkflow)`` tuples, one per shard, in the
        same order as ``split_names``.

    Raises:
        ValueError: On invalid argument combinations or constraint violations.
        FileNotFoundError: If ``csv_path`` does not exist.
    """
    import numpy as np

    n_shards = len(split_names)
    if n_shards < 2:
        raise ValueError("split_names must contain at least 2 entries.")

    n_strategies = sum(
        [fractions is not None, by_natoms is not None, by_column is not None]
    )
    if n_strategies > 1:
        raise ValueError(
            "Specify at most one split strategy: fractions, by_natoms, or by_column."
        )

    db_dir = Path(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    print(f"Reading {csv_path} ...")
    df = pd.read_csv(csv_path)
    n = len(df)

    if by_natoms is not None:
        if len(by_natoms) != n_shards - 1:
            raise ValueError(
                f"by_natoms must have len(split_names) - 1 = {n_shards - 1} "
                f"boundary value(s), got {len(by_natoms)}."
            )
        natoms_arr = (
            df[geometry_column]
            .apply(lambda x: len(parse_xyz_elements(str(x))) if not pd.isna(x) else 0)
            .to_numpy()
        )
        shards = np.full(n, n_shards - 1, dtype=int)
        prev = 0
        for shard_i, boundary in enumerate(by_natoms):
            mask = (natoms_arr >= prev) & (natoms_arr < boundary)
            shards[mask] = shard_i
            prev = boundary
        # rows with natoms >= last boundary already default to n_shards - 1
        df = df.copy()
        df["_shard"] = shards

    elif by_column is not None:
        if by_values is None:
            raise ValueError("by_column requires by_values.")
        if len(by_values) != n_shards - 1:
            raise ValueError(
                f"by_values must have len(split_names) - 1 = {n_shards - 1} "
                f"entry/entries (remainder goes to last shard), got {len(by_values)}."
            )
        col_str = df[by_column].astype(str)
        shards = np.full(n, n_shards - 1, dtype=int)
        for shard_i, val in enumerate(by_values):
            shards[col_str == str(val)] = shard_i
        df = df.copy()
        df["_shard"] = shards

    else:
        # Random split (equal or weighted by fractions)
        if fractions is None:
            fractions = [1.0 / n_shards] * n_shards
        if len(fractions) != n_shards:
            raise ValueError(
                f"fractions must have the same length as split_names ({n_shards}), "
                f"got {len(fractions)}."
            )
        total_frac = sum(fractions)
        if abs(total_frac - 1.0) > 1e-6:
            raise ValueError(f"fractions must sum to 1.0, got {total_frac:.6f}.")
        counts = [int(round(f * n)) for f in fractions]
        counts[-1] += n - sum(counts)  # absorb rounding error into last shard

        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(n)
        shards = np.empty(n, dtype=int)
        offset = 0
        for shard_i, count in enumerate(counts):
            shards[shuffled[offset : offset + count]] = shard_i
            offset += count
        df = df.copy()
        df["_shard"] = shards

    results: list[tuple[Path, ArchitectorWorkflow]] = []
    for shard_i, name in enumerate(split_names):
        shard_df = df[df["_shard"] == shard_i].drop(columns=["_shard"])
        db_path = db_dir / f"{db_name}_{name}.db"
        create_workflow_db(
            csv_path=shard_df,
            db_path=db_path,
            geometry_column=geometry_column,
            charge_column=charge_column,
            spin_column=spin_column,
            batch_size=batch_size,
            extra_columns=extra_columns,
        )
        workflow = ArchitectorWorkflow(db_path)
        results.append((db_path, workflow))

    return results


def update_job_status(
    workflow: ArchitectorWorkflow,
    job_dir: str | Path,
    job_id: int,
    extract_metrics: bool = True,
    unzip: bool = False,
) -> JobStatus:
    """Update a job's status by checking its output files.

    Uses parse_job_metrics() which calls check_file_termination() to robustly
    detect job completion status, including normal termination, errors, aborted
    runs, and timeouts.

    Args:
        workflow: ArchitectorWorkflow instance.
        job_dir: Directory containing job output files.
        job_id: Database ID of the job.
        extract_metrics: If True, extract and store max_forces and scf_steps.
        unzip: If True, handle gzipped output files (quacc).

    Returns:
        The new status of the job (COMPLETED, FAILED, or TIMEOUT).
    """
    from ..utils.analysis import find_timings_and_cores, parse_job_metrics

    job_dir = Path(job_dir)
    if not job_dir.exists():
        workflow.update_status(
            job_id, JobStatus.FAILED, error_message="Job directory not found"
        )
        return JobStatus.FAILED

    # Extract metrics
    if extract_metrics:
        try:
            metrics = parse_job_metrics(job_dir, unzip=unzip)

            # Determine job status based on termination check
            # Check for timeout first, then success, then failed
            if metrics.get("is_timeout", False):
                new_status = JobStatus.TIMEOUT
            elif metrics["success"]:
                new_status = JobStatus.COMPLETED
            else:
                new_status = JobStatus.FAILED

            # Extract timing info for successful jobs
            wall_time = None
            n_cores = None
            if new_status == JobStatus.COMPLETED:
                # Find the log file for timing extraction
                log_file = None
                for pattern in ["*.out", "orca.out", "*.log"]:
                    matches = [
                        m
                        for m in job_dir.glob(pattern)
                        if not re.match(r"^orca_atom\d+\.out$", m.name)
                    ]
                    if matches:
                        log_file = str(matches[0])
                        break

                if log_file:
                    try:
                        n_cores, time_dict = find_timings_and_cores(log_file)
                        if time_dict and "Total" in time_dict:
                            wall_time = time_dict["Total"]
                    except Exception:
                        # Timing extraction is best-effort, don't fail on errors
                        pass

            workflow.update_job_metrics(
                job_id,
                job_dir=str(job_dir),
                max_forces=metrics.get("max_forces"),
                scf_steps=metrics.get("scf_steps"),
                final_energy=metrics.get("final_energy"),
                error_message=metrics.get("error") if not metrics["success"] else None,
                wall_time=wall_time,
                n_cores=n_cores,
            )

            workflow.update_status(job_id, new_status)
            return new_status

        except Exception as e:
            workflow.update_status(job_id, JobStatus.FAILED, error_message=str(e))
            return JobStatus.FAILED
    else:
        # Just check termination
        from ..utils.status import check_job_termination

        result = check_job_termination(str(job_dir))

        if result == 1:
            new_status = JobStatus.COMPLETED
        elif result == -2:
            new_status = JobStatus.TIMEOUT
        elif result == -1:
            new_status = JobStatus.FAILED
        else:
            new_status = JobStatus.RUNNING

        workflow.update_status(job_id, new_status)
        return new_status
