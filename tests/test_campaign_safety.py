"""Regression tests: no wiped roots, no double-claimed or clobbered jobs."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from oact_utilities.scripts.extract_metrics_manual import _find_job_dirs
from oact_utilities.workflows import dashboard, submit_jobs
from oact_utilities.workflows.architector_workflow import (
    ArchitectorWorkflow,
    JobStatus,
)
from oact_utilities.workflows.clean import (
    MARKER_FILENAME,
    _purge_failed_job,
    _resolve_job_dir,
)
from oact_utilities.workflows.dashboard import (
    fix_unlinked_jobs,
    recover_orphaned_jobs,
    update_all_statuses,
)

DONE = "****ORCA TERMINATED NORMALLY****\n"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "wf.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE structures (id INTEGER PRIMARY KEY, orig_index INTEGER, "
        "elements TEXT, natoms INTEGER, status TEXT, charge INTEGER, spin INTEGER, "
        "geometry TEXT, job_dir TEXT, max_forces REAL, scf_steps INTEGER, "
        "final_energy REAL, error_message TEXT, fail_count INTEGER DEFAULT 0, "
        "wall_time REAL, n_cores INTEGER, optimizer TEXT, worker_id TEXT, "
        "updated_at TIMESTAMP)"
    )
    conn.executemany(
        "INSERT INTO structures (id, orig_index, elements, natoms, status, charge, "
        "spin, geometry) VALUES (?, ?, 'U;O', 2, 'to_run', 0, 1, "
        "'U 0 0 0\nO 0 0 1.8')",
        [(i, i) for i in range(1, 201)],
    )
    conn.commit()
    conn.close()
    return path


def _row(db: Path, job_id: int) -> tuple:
    conn = sqlite3.connect(db)
    row = conn.execute(
        "SELECT status, worker_id, fail_count FROM structures WHERE id = ?", (job_id,)
    ).fetchone()
    conn.close()
    return row


@pytest.mark.parametrize("reroot", [False, True])
@pytest.mark.parametrize("stored", ["", "  ", ".", "job_1/.."])
def test_resolve_job_dir_never_returns_root(
    tmp_path: Path, stored: str, reroot: bool
) -> None:
    assert _resolve_job_dir(stored, tmp_path, reroot=reroot) is None


def test_resolve_job_dir_rejects_absolute_root(tmp_path: Path) -> None:
    assert _resolve_job_dir(str(tmp_path), tmp_path) is None


def test_purge_failed_keeps_job_completed_on_disk(db: Path, tmp_path: Path) -> None:
    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    (job_dir / "orca.out").write_text(DONE)
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, JobStatus.FAILED)
    _, freed, errors = _purge_failed_job(job_dir, tmp_path, db, 1, True, {})
    assert freed == 0 and "completed on disk" in errors[0]
    assert (job_dir / "orca.out").exists()
    assert not (job_dir / MARKER_FILENAME).exists()


def test_racing_claims_never_overlap(db: Path) -> None:
    ids = list(range(1, 201))
    won: dict[str, list[int]] = {}
    barrier = threading.Barrier(4)

    def claim(name: str) -> None:
        with ArchitectorWorkflow(db) as wf:
            barrier.wait()
            won[name] = []
            for i in range(0, 200, 10):
                won[name] += wf.mark_jobs_as_running(ids[i : i + 10], worker_id=name)

    threads = [threading.Thread(target=claim, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(j for jobs in won.values() for j in jobs) == ids
    for name, jobs in won.items():
        assert all(_row(db, j)[1] == name for j in jobs)


def test_release_claims_leaves_finished_and_reclaimed_rows(db: Path) -> None:
    with ArchitectorWorkflow(db) as wf:
        wf.mark_jobs_as_running([1, 2], worker_id="A")
        wf.mark_jobs_as_running([3], worker_id="B")
        wf.update_status(2, JobStatus.COMPLETED)
        submit_jobs._release_claims(wf, [1, 2, 3], "A")
    assert _row(db, 1)[:2] == ("to_run", None)
    assert _row(db, 2)[0] == "completed"
    assert _row(db, 3)[:2] == ("running", "B")


def test_traditional_submit_runs_only_claimed_jobs(db: Path, tmp_path: Path) -> None:
    real_check = submit_jobs._skip_finished_on_disk

    def rival_claims_job_1(jobs, *args, **kwargs):
        with ArchitectorWorkflow(db) as rival:
            rival.mark_jobs_as_running([1], worker_id="rival")
        return real_check(jobs, *args, **kwargs)

    with (
        ArchitectorWorkflow(db) as wf,
        patch.object(submit_jobs, "_skip_finished_on_disk", rival_claims_job_1),
        patch.object(submit_jobs.subprocess, "run") as run,
    ):
        run.return_value.stdout = "ok"
        submitted = submit_jobs.submit_batch(
            wf, tmp_path / "jobs", batch_size=3, scheduler="flux", randomize=False
        )
    assert submitted == [2, 3]
    assert not (tmp_path / "jobs" / "job_1").exists()
    assert _row(db, 1)[:2] == ("running", "rival")


def test_disk_check_does_not_fail_a_job_claimed_elsewhere(
    db: Path, tmp_path: Path
) -> None:
    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    (job_dir / "orca.out").write_text("aborting the run\n")
    with ArchitectorWorkflow(db) as wf:
        stale = wf.get_jobs_by_status(JobStatus.TO_RUN, limit=1)
        wf.mark_jobs_as_running([1], worker_id="rival")
        submit_jobs._skip_finished_on_disk(stale, tmp_path, "job_{orig_index}", wf)
    assert _row(db, 1) == ("running", "rival", 0)


def test_orphan_reset_keeps_fail_count(db: Path) -> None:
    with ArchitectorWorkflow(db) as wf:
        wf.mark_jobs_as_running([1], worker_id="dead")
        wf.mark_jobs_as_running([2], worker_id="live")
        with patch(
            "oact_utilities.utils.scheduler.get_active_scheduler_jobs",
            return_value={"live"},
        ):
            recover_orphaned_jobs(wf, "slurm")
    assert _row(db, 1) == ("to_run", None, 0)
    assert _row(db, 2) == ("running", "live", 0)


def test_max_fail_count_spares_completed_and_running(db: Path) -> None:
    with ArchitectorWorkflow(db) as wf:
        for job_id, status in [
            (1, JobStatus.COMPLETED),
            (2, JobStatus.RUNNING),
            (3, JobStatus.TO_RUN),
        ]:
            wf.update_status(job_id, status, increment_fail_count=True)
        wf.make_jobs_failed_with_max_fail_count(1)
    assert [_row(db, i)[0] for i in (1, 2, 3)] == ["completed", "running", "failed"]


def test_fix_unlinked_spares_unsubmitted_and_honours_marker(
    db: Path, tmp_path: Path
) -> None:
    purged = tmp_path / "job_2"
    purged.mkdir()
    (purged / MARKER_FILENAME).write_text("{}")
    with ArchitectorWorkflow(db) as wf:
        fix_unlinked_jobs(wf, str(tmp_path), job_dir_pattern="job_{orig_index}")
    assert _row(db, 1) == ("to_run", None, 0)
    assert _row(db, 2)[0] == "failed"


@pytest.mark.parametrize("parallel", [True, False])
def test_reset_failed_job_reruns(db: Path, tmp_path: Path, parallel: bool) -> None:
    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    (job_dir / "orca.out").write_text("aborting the run\n")
    (job_dir / "orca_metrics.json").write_text("{}")
    (job_dir / "orca.gbw").write_text("orbitals")
    (job_dir / "step_000").mkdir()

    def update(wf: ArchitectorWorkflow) -> None:
        update_all_statuses(
            wf, tmp_path, "job_{orig_index}", parallel_status_check=parallel
        )

    with ArchitectorWorkflow(db) as wf:
        wf._execute_with_retry("DELETE FROM structures WHERE id != 1")
        wf._commit_with_retry()
        wf.mark_jobs_as_running([1], worker_id="A")
        for attempt in (1, 2):
            update(wf)
            assert _row(db, 1)[0::2] == ("failed", attempt)
            wf.reset_failed_jobs()
            update(wf)
            assert _row(db, 1)[0::2] == ("to_run", attempt)

            for dry_run in (True, False):
                with patch.object(submit_jobs.subprocess, "run") as run:
                    run.return_value.stdout = "ok"
                    ids = submit_jobs.submit_batch(
                        wf,
                        tmp_path,
                        batch_size=1,
                        job_dir_pattern="job_{orig_index}",
                        dry_run=dry_run,
                    )
                assert ids == [1]
                assert (job_dir / "orca.out").exists() is dry_run

            update(wf)
            assert _row(db, 1)[0::2] == ("running", attempt)
            archived = job_dir / f"failed_attempt_{attempt}"
            assert (archived / "orca.out").read_text() == "aborting the run\n"
            assert not (job_dir / "orca.gbw").exists()
            assert not (job_dir / "step_000").exists()
            assert (job_dir / "orca.inp").exists()
            (job_dir / "orca.out").write_text("aborting the run\n")
        for name in ("orca_metrics.json", "orca.gbw", "step_000"):
            assert (job_dir / "failed_attempt_1" / name).exists()
    assert _find_job_dirs(tmp_path, recursive=True) == [job_dir]


def test_first_submit_keeps_a_seeded_gbw(tmp_path: Path) -> None:
    (tmp_path / "orca.gbw").write_text("seed")
    submit_jobs._archive_previous_attempt(tmp_path)
    assert [f.name for f in tmp_path.iterdir()] == ["orca.gbw"]


def test_reset_job_finished_on_disk_is_not_rerun(db: Path, tmp_path: Path) -> None:
    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    (job_dir / "orca.out").write_text(DONE)
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, JobStatus.FAILED)
        wf.reset_failed_jobs()
        jobs = [j for j in wf.get_jobs_by_status(JobStatus.TO_RUN) if j.id == 1]
        assert not submit_jobs._skip_finished_on_disk(
            jobs, tmp_path, "job_{orig_index}", wf
        )
    assert _row(db, 1)[0] == "completed"


def test_reset_counts_a_failure_that_was_never_counted(db: Path) -> None:
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, JobStatus.FAILED)
        wf.update_status(2, JobStatus.TIMEOUT)
        wf.reset_failed_jobs()
        wf.reset_timeout_jobs()
    assert _row(db, 1)[0::2] == ("to_run", 1)
    assert _row(db, 2)[0::2] == ("to_run", 0)


def test_marker_cycles_do_not_raise_fail_count(db: Path, tmp_path: Path) -> None:
    (tmp_path / "job_1").mkdir()
    (tmp_path / "job_1" / MARKER_FILENAME).write_text("{}")
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, JobStatus.FAILED, increment_fail_count=True)
        for parallel in (True, False):
            wf.reset_failed_jobs()
            update_all_statuses(
                wf, tmp_path, "job_{orig_index}", parallel_status_check=parallel
            )
            assert _row(db, 1)[0::2] == ("failed", 1)


def test_fix_unlinked_keeps_a_reset_job_ready(db: Path, tmp_path: Path) -> None:
    job_dir = tmp_path / "job_1"
    job_dir.mkdir()
    (job_dir / "orca.out").write_text("aborting the run\n")
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, JobStatus.FAILED, increment_fail_count=True)
        wf.reset_failed_jobs()
        fix_unlinked_jobs(wf, str(tmp_path), job_dir_pattern="job_{orig_index}")
    assert _row(db, 1) == ("to_run", None, 1)


@pytest.mark.parametrize("parallel", [True, False])
def test_queued_job_timeout_is_not_a_failure(
    db: Path, tmp_path: Path, parallel: bool
) -> None:
    (tmp_path / "job_1").mkdir()
    with ArchitectorWorkflow(db) as wf:
        wf.mark_jobs_as_running([1], worker_id="A")
        with patch.object(dashboard, "check_job_termination", return_value=-2):
            update_all_statuses(
                wf, tmp_path, "job_{orig_index}", parallel_status_check=parallel
            )
    assert _row(db, 1)[0::2] == ("timeout", 0)


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize(
    ("old", "code", "expected"),
    [
        (JobStatus.RUNNING, -1, ("failed", 1)),
        (JobStatus.RUNNING, -2, ("timeout", 1)),
        (JobStatus.TIMEOUT, -1, ("failed", 0)),
        (JobStatus.TIMEOUT, 0, ("timeout", 0)),
        (JobStatus.FAILED, 0, ("failed", 0)),
        (JobStatus.TO_RUN, -2, ("to_run", 0)),
        (JobStatus.TO_RUN, 0, ("to_run", 0)),
        (JobStatus.TO_RUN, -1, ("failed", 0)),
        (JobStatus.RUNNING, 1, ("completed", 0)),
    ],
)
def test_dashboard_counts_new_failures_only(
    db: Path, tmp_path: Path, parallel: bool, old: JobStatus, code: int, expected: tuple
) -> None:
    (tmp_path / "job_1").mkdir()
    (tmp_path / "job_1" / "orca.out").write_text("partial\n")
    with ArchitectorWorkflow(db) as wf:
        wf.update_status(1, old)
        with patch.object(dashboard, "check_job_termination", return_value=code):
            update_all_statuses(
                wf, tmp_path, "job_{orig_index}", parallel_status_check=parallel
            )
    assert _row(db, 1)[0::2] == expected
