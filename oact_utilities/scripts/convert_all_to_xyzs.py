"""Convert all ORCA job collections in /eagle/BLASTNet to a single extxyz file.

Processes every completed job across all v0-v3 sources, parallelizing over
all CPUs, and writes a combined extended XYZ file suitable for MLIP (fairchem) training.

=== How it works ===

1. COLLECT JOB DIRECTORIES
   Iterates over _SOURCES (a list of (name, path, glob) tuples). For each
   source, globs for matching subdirectories (e.g. job_*, barfoot_*,
   carpenter_*). Paths can be relative to --base-dir or absolute.

2. RESUME (automatic, unless --wipe)
   By default, scans the existing output extxyz file for job_path values
   in comment lines, and loads the failures cache file
   (<output>.failures.jsonl) for previously failed jobs. Any job whose
   resolved path appears in either set is skipped. A trailing partial
   frame (from a crash or walltime kill mid-write) is truncated so the
   file always resumes at a clean frame boundary. Pass --retry-failures
   to ignore the failures cache and re-attempt previously failed jobs
   (e.g. after re-running ORCA on them). Pass --wipe to delete all
   output files and start completely from scratch.

3. PER-JOB PROCESSING (parallel, via ThreadPoolExecutor)
   For each job directory, parse_job_dir() in post_process_ishan.py does:

   a. Find orca.engrad -- required for positions, forces, and energy.
      If missing, the job is skipped ("no_engrad").

   b. Build metrics via _build_metrics(), which tries three paths in order:

      FAST PATH 1: generator_metrics.json (written by the oact generator
      pipeline). Contains mulliken/loewdin charges+spins, SCF cycles,
      integrated densities (N(Alpha), N(Beta)), S^2, HOMO/LUMO energies,
      and num_electrons_scf. If this file exists and looks valid, no
      orca.out parsing is needed at all.

      FAST PATH 2: orca_metrics.json (written by the oact dashboard).
      Contains termination status, mulliken populations, and scf_steps.
      Missing fields (integrated densities, S^2, HOMO-LUMO gap,
      num_electrons_scf) are filled from orca.property.txt (tiny file,
      ~1k lines) and targeted grep calls on orca.out.

      SLOW PATH: No pre-existing JSON. Parses everything from scratch:
        - tail -10 orca.out for "ORCA TERMINATED NORMALLY"
        - grep -c "SCF CONVERGED AFTER" for SCF cycle count
        - grep -n + sed for MULLIKEN/LOEWDIN population tables
        - grep for N(Alpha), N(Beta), N(Total), S^2, Number of Electrons
        - grep -n + sed for ORBITAL ENERGIES table (HOMO-LUMO gap)
        - orca.property.txt for integrated densities and num_electrons_scf
      All grep/sed/tail calls are subprocesses -- orca.out files can be
      millions of lines and are never read into Python.

   c. Validate required fields. The job is skipped if any of these are
      missing: mulliken_population, scf_steps, integrated_densities,
      s_squared_expectation, homo_lumo_gap.

   d. Parse charge and spin from orca.inp ("* xyz charge spin" line).

   e. Parse orca.engrad for atomic numbers, positions (Bohr), energy
      (Hartree), and gradients (Eh/Bohr).

   f. Build an ASE Atoms object with:
      - positions in Angstrom (converted from Bohr)
      - energy in eV (converted from Hartree)
      - forces in eV/Ang (gradient sign-flipped and converted)
      - atoms.info: charge, spin, job_id, fmax, num_electrons_total
        (sum of atomic numbers minus charge), num_electrons_scf
        (post-ECP electron count from ORCA), scf_steps,
        integrated_densities, s_squared_expectation, homo_lumo_gap
      - atoms.arrays: actinide_mask, mulliken_charges, mulliken_spins,
        loewdin_charges, loewdin_spins

4. STREAMING WRITE (main thread only)
   Each successfully parsed Atoms frame gets job_path set to the resolved
   absolute path of the source job directory, then is written immediately
   to the output extxyz file (append mode) and flushed, so the file
   always ends at a frame boundary and progress is visible from other
   nodes while the job runs.

5. FAILURES CACHE
   Failed jobs are streamed to <output>.failures.jsonl as they happen
   (one {"job_path": ..., "reason": ...} per line, flushed per line).
   This is crash-safe: even if the job is interrupted, all failures up
   to that point are recorded. On resume, these are loaded and skipped
   (unless --retry-failures is set, which truncates the failures file).

6. MONITORING AND CRASH SAFETY
   Every ~30s a PROGRESS heartbeat is logged (counts, rate, ETA) and
   <output>.progress.json is rewritten with the same numbers -- watch
   either from a login node while the batch job runs. Worker exceptions
   are caught and recorded as failures (reason "exception:<Type>"; the
   first few with full tracebacks). A fatal main-loop error, Ctrl-C, or
   SIGTERM (what PBS sends at walltime) cancels all pending jobs
   immediately, flushes both output files, and still writes the summary
   -- the run can then simply be resubmitted to continue.

7. SUMMARY
   At the end, writes <output>.summary.json with CUMULATIVE totals:
   prior cached successes (from extxyz) + prior cached failures (from
   JSONL) + current run results. Also logs a DROP STATISTICS table to
   stderr with cumulative failure reason counts.

=== Data sources ===

  v0:  act_222_santi, act_226_santi, act_226_michael (moved to oact),
       nonact_222_santi, nonact_226_michael, nonact_226_santi
  v1:  ritwik_226 (moved to oact/226), nonact_4_06
  v2:  barfoot_wave1, carpenter_wave1 (2026-09 reorg consolidated the old
       barfoot/carpenter/carpenter_barfoot top-level dirs), carpenter_push
  v3:  act_4_06_chunk_0, act_4_06_chunk_1 (moved to oact/4_06),
       sandia_406_chunk4, sandia_531_chunk02, sandia_531_chunk07
       (carpenter_act_push was deleted from disk)
  v4:  raider pushes (4), barfoot actinide pushes (3), carpenter
       pushes (3), sandia_nonact_531_chunk0, oact 531 chunks

See docs/DATA_SOURCES.md for full provenance, DB verification, and version mapping.

=== Units in output ===

    energy   : eV  (converted from Hartree)
    forces   : eV/Angstrom  (converted from Eh/Bohr, sign-flipped from gradient)
    positions: Angstrom  (converted from Bohr)

=== Usage ===

    # Run (automatically resumes if output files exist):
    python -m oact_utilities.scripts.convert_all_to_xyzs \\
        --base-dir /eagle/BLASTNet \\
        --output /eagle/BLASTNet/fairchem_data_ishan/v4_all_structures.extxyz \\
        --workers 64

    # Re-attempt previously failed jobs (e.g. after re-running ORCA, or after
    # in-flight sources finish more jobs, or after permissions are granted):
    python -m oact_utilities.scripts.convert_all_to_xyzs \\
        --base-dir /eagle/BLASTNet \\
        --output /eagle/BLASTNet/fairchem_data_ishan/v4_all_structures.extxyz \\
        --workers 64 --retry-failures

    # Start completely from scratch (wipes existing output):
    python -m oact_utilities.scripts.convert_all_to_xyzs \\
        --base-dir /eagle/BLASTNet \\
        --output /eagle/BLASTNet/fairchem_data_ishan/v4_all_structures.extxyz \\
        --workers 64 --wipe
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ase import Atoms
from ase.io.extxyz import write_extxyz
from tqdm import tqdm

from oact_utilities.utils.post_process_ishan import _setup_logger, parse_job_dir

# ---------------------------------------------------------------------------
# Source definitions
# ---------------------------------------------------------------------------

# Each entry: (source_name, relative_path_from_base_dir, glob_pattern)
# Paths are relative to --base-dir so the script is portable.
# glob_pattern defaults to "job_*" if omitted (2-tuple).
SourceDef = tuple[str, str] | tuple[str, str, str]

_SOURCES: list[SourceDef] = [
    # v0 sources
    ("act_222_santi",      "act_222_santi/jobs_parsl"),
    ("act_226_santi",      "act_226_santi/jobs_parsl"),
    # BLASTNet copy is partial (5,242 of 21,809); full copy lives on oact
    ("act_226_michael",    "/lus/eagle/projects/oact/226/act_226_michael/jobs_parsl"),
    ("nonact_222_santi",   "nonact_222_santi/jobs_parsl"),
    ("nonact_226_michael", "nonact_226_michael/jobs_parsl"),
    ("nonact_226_santi",   "nonact_226_santi/jobs_parsl"),
    # v1 additions
    ("ritwik_226",         "/lus/eagle/projects/oact/226/ritwik_226/jobs_parsl"),
    ("nonact_4_06",        "nonact_4_06/jobs_parsl"),
    # v2 additions (2026-09 reorg: old top-level barfoot_*/carpenter_* dirs,
    # including the former carpenter_barfoot entry, were merged into wave1 dirs)
    ("barfoot_wave1",      "barfoot/wave1", "barfoot_*"),
    ("carpenter_wave1",    "carpenter/wave1_carpenter_act", "carpenter_*"),
    ("carpenter_push",     "carpenter/08052026-nonactinide-push", "carpenter_job_*"),
    # v3 additions (carpenter_act_push / 20260606-actinide-push was deleted from disk)
    ("act_4_06_chunk_0",   "act_4_06_chunk_0/jobs_parsl"),
    ("act_4_06_chunk_1",   "/lus/eagle/projects/oact/4_06/act_4_06_chunk_1/jobs_parsl_backup"),
    ("sandia_406_chunk4",  "sandia/act_406_chunk4/jobs_parsl"),
    ("sandia_531_chunk02", "sandia/act_531_chunk02/jobs_parsl"),
    ("sandia_531_chunk07", "sandia/act_531_chunk07/jobs_parsl"),
    # v4 additions
    ("raider_0722_act",       "raider/20260722-actinide-push",       "raider_*"),
    ("raider_0724_act",       "raider/20260724-actinide-push",       "raider_*"),
    ("raider_0812_nonact",    "raider/20260812-nonactinide-push",    "raider_*"),
    ("raider_0828_act",       "raider/20260828-actinide-push",       "raider_*"),
    ("barfoot_0722_act",      "barfoot/20260722-actinide-push",      "barfoot_*"),
    ("barfoot_0812_act",      "barfoot/20260812-actinide-push",      "barfoot_*"),
    ("barfoot_0828_act",      "barfoot/20260828-actinide-push",      "barfoot_*"),
    ("carpenter_0812_nonact", "carpenter/08122026-nonactinide-push", "carpenter_*"),
    ("carpenter_0722_act",    "carpenter/20260722-actinide-transfer", "carpenter_*"),
    ("carpenter_0828_act",    "carpenter/20260828-actinide-push",    "carpenter_*"),
    ("sandia_nonact_531_chunk0", "sandia/nonact_531_chunk0/jobs_parsl"),
    # oact 531 chunks (all readable since santiago's 2026-09-14 g+rX chmod)
    ("oact_act_531_chunk10",    "/lus/eagle/projects/oact/531/act_531_chunk10/jobs_parsl"),
    ("oact_act_531_chunk12",    "/lus/eagle/projects/oact/531/act_531_chunk12/jobs_parsl"),
    ("oact_act_531_chunk14",    "/lus/eagle/projects/oact/531/act_531_chunk14/jobs_parsl"),
    ("oact_act_531_chunk15",    "/lus/eagle/projects/oact/531/act_531_chunk15/jobs_parsl"),
    ("oact_act_531_chunk16",    "/lus/eagle/projects/oact/531/act_531_chunk16/jobs_parsl"),
    ("oact_nonact_531_chunk05", "/lus/eagle/projects/oact/531/nonact_531_chunk05/jobs_parsl"),
    ("oact_nonact_531_chunk06", "/lus/eagle/projects/oact/531/nonact_531_chunk06/jobs_parsl"),
    # sandia campaigns on oact (job_* dirs sit directly in the campaign dir)
    ("oact_sandia_afir_v1_02",  "/lus/eagle/projects/oact/sandia/afir_v1/afir_v1_02"),
    ("oact_sandia_entropy_grad_0", "/lus/eagle/projects/oact/sandia/entropy_grad/entropy_grad_0"),
    ("oact_sandia_entropy_grad_1", "/lus/eagle/projects/oact/sandia/entropy_grad/entropy_grad_1"),
]

_DEFAULT_BASE_DIR = "/eagle/BLASTNet"
_DEFAULT_OUTPUT_SUBPATH = "fairchem_data_ishan/v4_all_structures.extxyz"
_HEARTBEAT_SECS = 30
_MAX_WORKER_TRACEBACKS = 10


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------

_JOB_PATH_RE = re.compile(r'job_path="?([^"\s]+)"?')


def _failures_path(output_path: Path) -> Path:
    """Return the failures cache path for a given output extxyz path."""
    return output_path.with_suffix("").with_suffix(".failures.jsonl")


def _load_failures(
    output_path: Path, logger: logging.Logger,
) -> dict[str, str]:
    """Load job_path -> reason from the JSONL failures cache.

    Returns empty dict if missing.
    """
    path = _failures_path(output_path)
    if not path.exists():
        return {}
    failed: dict[str, str] = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    jp = entry.get("job_path")
                    reason = entry.get("reason", "unknown")
                    if jp:
                        failed[jp] = reason
                except json.JSONDecodeError:
                    pass
    except OSError:
        logger.warning("Could not read failures cache %s, starting fresh", path)
        return {}
    logger.info("Resume: loaded %d cached failures from %s", len(failed), path)
    return failed


def _scan_existing_job_paths(extxyz_path: Path, logger: logging.Logger) -> set[str]:
    """Extract job_path values from an existing extxyz file by scanning comment lines.

    The extxyz format repeats: line 1 = natoms, line 2 = comment (key=value pairs),
    then natoms lines of atom data. Opened in binary mode so tell() offsets are
    exact byte positions. If the file ends with a partial frame (crash or
    walltime kill mid-write), it is truncated back to the last complete frame
    so subsequent appends keep the file well-formed.
    """
    done: set[str] = set()
    if not extxyz_path.exists() or extxyz_path.stat().st_size == 0:
        return done
    file_size = extxyz_path.stat().st_size
    last_good = 0
    with open(extxyz_path, "rb+") as f:
        while True:
            header = f.readline()
            if not header:
                break
            try:
                natoms = int(header.strip())
            except ValueError:
                break
            comment = f.readline()
            if not comment or not comment.endswith(b"\n"):
                break
            line = b"\n"
            for _ in range(natoms):
                line = f.readline()
                if not line:
                    break
            if not line.endswith(b"\n"):
                break
            m = _JOB_PATH_RE.search(comment.decode(errors="replace"))
            if m:
                done.add(m.group(1))
            last_good = f.tell()
        if last_good < file_size:
            logger.warning(
                "Truncating partial trailing frame in %s: %d -> %d bytes",
                extxyz_path, file_size, last_good,
            )
            f.truncate(last_good)
    logger.info("Resume: found %d existing frames in %s", len(done), extxyz_path)
    return done


# ---------------------------------------------------------------------------
# Job collection
# ---------------------------------------------------------------------------


def _collect_jobs(
    base_dir: Path,
    sources: list[SourceDef],
    logger: logging.Logger,
) -> tuple[list[tuple[str, Path]], dict[str, int]]:
    """Glob all sources for job dirs, in parallel, preserving source order.

    Source dirs are resolved (symlinks expanded, e.g. /eagle -> /lus/eagle)
    before globbing, so every returned job dir path is already absolute and
    resolved -- no per-job resolve() calls are needed downstream.

    Returns:
        (all_jobs, per_source_totals) where all_jobs is a list of
        (source_name, job_dir) pairs.
    """

    def _glob_source(entry: SourceDef) -> tuple[str, list[Path] | None]:
        name, rel = entry[0], entry[1]
        pattern = entry[2] if len(entry) > 2 else "job_*"
        rel_path = Path(rel)
        src_dir = rel_path if rel_path.is_absolute() else base_dir / rel_path
        if not src_dir.exists():
            return name, None
        src_dir = src_dir.resolve()
        return name, sorted(
            (p for p in src_dir.glob(pattern) if p.is_dir()),
            key=lambda p: p.name,
        )

    all_jobs: list[tuple[str, Path]] = []
    per_source_totals: dict[str, int] = {}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, job_dirs in pool.map(_glob_source, sources):
            if job_dirs is None:
                logger.warning("Source dir not found, skipping: %s", name)
                continue
            if not job_dirs:
                logger.warning("No job dirs matched for source %s, skipping", name)
                continue
            logger.info("Source %-25s %d job dirs", name, len(job_dirs))
            per_source_totals[name] = len(job_dirs)
            all_jobs.extend((name, jd) for jd in job_dirs)
    logger.info(
        "Collected %d job dirs from %d sources in %.1f s",
        len(all_jobs), len(per_source_totals), time.monotonic() - t0,
    )
    return all_jobs, per_source_totals


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------


def convert_all(
    base_dir: str | Path,
    output_path: str | Path,
    workers: int | None = None,
    logger: logging.Logger | None = None,
    wipe: bool = False,
    retry_failures: bool = False,
    sources: list[SourceDef] | None = None,
) -> dict:
    """Extract all completed jobs from all local sources and write one extxyz.

    Automatically resumes from existing output files (extxyz + failures
    cache). Pass ``wipe=True`` to start fresh.

    Args:
        base_dir: Root directory containing the source folders.
        output_path: Path for the combined output extxyz file.
        workers: Thread pool size (default: os.cpu_count()).
        logger: Logger instance.
        wipe: If True, delete existing output and failures files and start
            from scratch. Default is to resume.
        retry_failures: If True, ignore the failures cache and re-attempt
            previously failed jobs (while still skipping successes).
        sources: List of (source_name, relative_path[, glob_pattern]) tuples.
            Paths are relative to base_dir unless absolute. glob_pattern
            defaults to ``job_*``. Defaults to _SOURCES.

    Returns:
        Summary dict with total/succeeded/failed counts, per_source breakdown,
        and failure_counts.
    """
    if logger is None:
        logger = _setup_logger("convert_all_to_xyzs")
    if workers is None:
        workers = os.cpu_count() or 4

    base_dir = Path(base_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done_paths: set[str] = set()
    prior_successes = 0
    cached_failures: dict[str, str] = {}
    fail_file_path = _failures_path(output_path)
    if wipe:
        logger.info("--wipe: starting fresh")
        output_path.write_bytes(b"")
        if fail_file_path.exists():
            fail_file_path.unlink()
            logger.info("Cleared failures cache %s", fail_file_path)
    else:
        done_paths = _scan_existing_job_paths(output_path, logger)
        prior_successes = len(done_paths)
        if retry_failures:
            logger.info("--retry-failures: truncating failures cache")
            fail_file_path.write_bytes(b"")
        else:
            cached_failures = _load_failures(output_path, logger)
            done_paths.update(cached_failures)

    all_jobs, per_source_totals = _collect_jobs(
        base_dir, sources or _SOURCES, logger
    )

    if done_paths:
        before = len(all_jobs)
        all_jobs = [
            (s, jd) for s, jd in all_jobs
            if str(jd) not in done_paths
        ]
        for src in per_source_totals:
            per_source_totals[src] = sum(
                1 for s, _ in all_jobs if s == src
            )
        logger.info("Resume: skipping %d already-done jobs", before - len(all_jobs))

    if not all_jobs:
        if prior_successes or cached_failures:
            logger.info(
                "Nothing to do: all %d jobs already cached (%d ok, %d failed).",
                prior_successes + len(cached_failures),
                prior_successes, len(cached_failures),
            )
        else:
            logger.error("No jobs found across all sources.")
        return {
            "total_jobs": prior_successes + len(cached_failures),
            "succeeded": prior_successes,
            "failed": len(cached_failures),
            "interrupted": False,
            "per_source": {}, "failure_counts": {},
        }

    logger.info("Total jobs to process: %d  (workers=%d)", len(all_jobs), workers)

    # Per-source accumulators
    per_source_ok: dict[str, int] = {s: 0 for s in per_source_totals}
    per_source_fail: dict[str, int] = {s: 0 for s in per_source_totals}
    failure_counts: dict[str, int] = {}
    per_source_failures: dict[str, dict[str, int]] = {s: {} for s in per_source_totals}

    # Streaming writer -- the main thread is the only writer; each frame is
    # flushed immediately so the file always ends at a frame boundary and
    # progress is visible from other nodes. ase_write(..., append=True)
    # re-parses the file on each call; writing to an open handle avoids that.
    total_written = 0
    current_fail = 0
    exc_lock = threading.Lock()
    exc_count = 0

    def _process(src_name: str, job_dir: Path) -> tuple[str, Path, Atoms | None, str | None]:
        nonlocal exc_count
        try:
            atoms, reason = parse_job_dir(job_dir, logger=logger)
            return src_name, job_dir, atoms, reason
        except Exception as exc:
            with exc_lock:
                exc_count += 1
                if exc_count <= _MAX_WORKER_TRACEBACKS:
                    logger.exception("Worker exception in %s", job_dir)
            return src_name, job_dir, None, f"exception:{type(exc).__name__}"

    def _record_failure(src_name: str, job_dir: Path, reason: str) -> None:
        nonlocal current_fail
        per_source_fail[src_name] += 1
        failure_counts[reason] = failure_counts.get(reason, 0) + 1
        src_fc = per_source_failures[src_name]
        src_fc[reason] = src_fc.get(reason, 0) + 1
        current_fail += 1
        fail_fh.write(json.dumps({"job_path": str(job_dir), "reason": reason}) + "\n")
        fail_fh.flush()

    def _handle_sigterm(signum: int, frame: object) -> None:
        raise SystemExit(f"received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    progress_path = output_path.with_suffix("").with_suffix(".progress.json")
    start_time = time.monotonic()
    last_beat = start_time
    interrupted = False

    out_fh = open(output_path, "a")
    fail_fh = open(fail_file_path, "a")
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(_process, s, jd) for s, jd in all_jobs]
        logger.info(
            "Submitted %d jobs to %d workers in %.1f s",
            len(futures), workers, time.monotonic() - start_time,
        )
        with tqdm(total=len(all_jobs), unit="job", mininterval=10) as pbar:
            for future in as_completed(futures):
                src_name, job_dir, atoms, reason = future.result()
                if atoms is not None:
                    try:
                        atoms.info["job_path"] = str(job_dir)
                        write_extxyz(out_fh, [atoms])
                        out_fh.flush()
                    except Exception:
                        logger.exception("Failed to write frame for %s", job_dir)
                        atoms, reason = None, "write_error"
                if atoms is not None:
                    per_source_ok[src_name] += 1
                    total_written += 1
                else:
                    _record_failure(src_name, job_dir, reason or "unknown")
                pbar.set_postfix(ok=total_written, fail=current_fail)
                pbar.update(1)

                now = time.monotonic()
                if now - last_beat >= _HEARTBEAT_SECS:
                    done = total_written + current_fail
                    rate = done / max(now - start_time, 1e-9)
                    eta_min = (len(all_jobs) - done) / max(rate, 1e-9) / 60.0
                    logger.info(
                        "PROGRESS %d/%d ok=%d fail=%d rate=%.1f job/s eta=%.1f min",
                        done, len(all_jobs), total_written, current_fail,
                        rate, eta_min,
                    )
                    progress_path.write_text(json.dumps({
                        "timestamp": time.time(),
                        "elapsed_s": round(now - start_time, 1),
                        "processed": done,
                        "total": len(all_jobs),
                        "ok": total_written,
                        "fail": current_fail,
                        "rate_job_per_s": round(rate, 2),
                        "eta_min": round(eta_min, 1),
                        "last_job": str(job_dir),
                    }, indent=2))
                    last_beat = now
    except (KeyboardInterrupt, SystemExit) as exc:
        interrupted = True
        logger.warning(
            "Interrupted (%s): cancelling pending jobs and flushing output", exc
        )
    except Exception:
        interrupted = True
        logger.exception(
            "Fatal error in main loop: cancelling pending jobs and flushing output"
        )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for fh in (out_fh, fail_fh):
            try:
                fh.close()
            except Exception:
                logger.exception("Error closing output file")
        signal.signal(signal.SIGTERM, prev_sigterm)

    logger.info(
        "Wrote %d frames to %s%s",
        total_written, output_path, " (interrupted)" if interrupted else "",
    )

    # Merge cached failure reasons into current-run failure_counts
    for reason in cached_failures.values():
        failure_counts[reason] = failure_counts.get(reason, 0) + 1

    cumulative_succeeded = prior_successes + total_written
    cumulative_failed = len(cached_failures) + current_fail

    summary = {
        "total_jobs": prior_successes + len(cached_failures) + len(all_jobs),
        "succeeded": cumulative_succeeded,
        "failed": cumulative_failed,
        "interrupted": interrupted,
        "current_run": {
            "queued": len(all_jobs),
            "processed": total_written + current_fail,
            "succeeded": total_written,
            "failed": current_fail,
        },
        "prior_cache": {
            "successes": prior_successes,
            "failures": len(cached_failures),
        },
        "per_source": {
            src: {
                "total": per_source_totals[src],
                "succeeded": per_source_ok.get(src, 0),
                "failed": per_source_fail.get(src, 0),
                "failure_counts": per_source_failures.get(src, {}),
            }
            for src in per_source_totals
        },
        "failure_counts": failure_counts,
    }

    summary_path = output_path.with_suffix("").with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    logger.info(
        "Done. %d succeeded (cumulative), %d failed (cumulative). Summary: %s",
        cumulative_succeeded,
        cumulative_failed,
        summary_path,
    )
    if failure_counts:
        _reason_labels = {
            "no_engrad": "No .engrad file",
            "no_out": "No orca.out file",
            "not_terminated": "Not terminated normally",
            "incomplete_engrad": "Incomplete engrad data",
            "bad_gradient": "Gradient length mismatch",
            "no_inp": "No orca.inp file",
            "inp_parse_failed": "Failed to parse orca.inp",
            "missing_mulliken": "Missing Mulliken population",
            "missing_scf_steps": "Missing SCF steps",
            "missing_integrated_densities": "Missing integrated densities",
            "missing_s_squared_expectation": "Missing S-squared expectation",
            "missing_homo_lumo_gap": "Missing HOMO-LUMO gap",
            "missing_num_electrons_scf": "Missing SCF electron count",
        }

        logger.info("")
        logger.info("=" * 60)
        logger.info("DROP STATISTICS")
        logger.info("=" * 60)
        logger.info("%-40s %s", "Reason", "Count")
        logger.info("-" * 60)
        for reason, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
            label = _reason_labels.get(reason, reason)
            logger.info("  %-38s %d", label, count)
        logger.info("-" * 60)
        logger.info("  %-38s %d", "TOTAL DROPPED", sum(failure_counts.values()))
        logger.info("")

        logger.info("PER-SOURCE BREAKDOWN")
        logger.info("-" * 60)
        for src in sorted(per_source_failures):
            src_fc = per_source_failures[src]
            if not src_fc:
                continue
            src_total = sum(src_fc.values())
            logger.info("%s  (%d dropped)", src, src_total)
            for reason, count in sorted(src_fc.items(), key=lambda x: -x[1]):
                label = _reason_labels.get(reason, reason)
                logger.info("    %-36s %d", label, count)
            logger.info("")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert all BLASTNet ORCA job dirs to a single extxyz file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Sources: see _SOURCES in this file and docs/DATA_SOURCES.md for
full provenance and per-source job counts (~569k job dirs as of 2026-09).

Output:
  <output>.extxyz            combined extxyz (all frames)
  <output>.failures.jsonl    streamed failure cache (one JSON per line)
  <output>.summary.json      per-source and failure breakdown
        """,
    )
    parser.add_argument(
        "--base-dir",
        default=_DEFAULT_BASE_DIR,
        help=f"Root directory containing source folders (default: {_DEFAULT_BASE_DIR}).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help=(
            "Output extxyz path "
            f"(default: <base-dir>/{_DEFAULT_OUTPUT_SUBPATH})."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel workers (default: os.cpu_count()).",
    )
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="Delete existing output and failures files and start from scratch. "
             "Without this flag, the script automatically resumes.",
    )
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help="Ignore the failures cache and re-attempt previously failed jobs "
             "(still skips successes already in the extxyz).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    level = logging.DEBUG if args.debug else logging.INFO
    logger = _setup_logger("convert_all_to_xyzs", level=level)

    output = args.output or str(Path(args.base_dir) / _DEFAULT_OUTPUT_SUBPATH)

    summary = convert_all(
        base_dir=args.base_dir,
        output_path=output,
        workers=args.workers,
        logger=logger,
        wipe=args.wipe,
        retry_failures=args.retry_failures,
    )

    if summary.get("interrupted") or summary["succeeded"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
