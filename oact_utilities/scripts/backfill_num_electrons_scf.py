#!/usr/bin/env python3
"""Backfill num_electrons_scf into an existing extxyz file.

Reads each frame's job_path from the comment line, looks up
NumOfElectrons from orca.property.txt, and rewrites the file
with num_electrons_scf=N inserted into each comment line.

Usage:
    python backfill_num_electrons_scf.py <input.extxyz> [--workers N] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_NELEC_RE = re.compile(r"&NumOfElectrons\s+\[&Type\s+\"Integer\"\]\s+(\d+)")
_JOB_PATH_RE = re.compile(r"job_path=(\S+)")


def _get_num_electrons_scf(job_path: str) -> int | None:
    """Read NumOfElectrons from orca.property.txt."""
    prop = Path(job_path) / "orca.property.txt"
    try:
        with open(prop) as f:
            for line in f:
                m = _NELEC_RE.search(line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return None


def _extract_job_paths(extxyz_path: Path) -> list[tuple[int, str]]:
    """First pass: collect (line_number, job_path) for comment lines missing num_electrons_scf."""
    pairs: list[tuple[int, str]] = []
    with open(extxyz_path) as f:
        line_no = 0
        while True:
            count_line = f.readline()
            if not count_line:
                break
            line_no += 1
            natoms = int(count_line.strip())

            comment_line = f.readline()
            line_no += 1
            if "num_electrons_scf=" not in comment_line:
                m = _JOB_PATH_RE.search(comment_line)
                if m:
                    pairs.append((line_no, m.group(1)))

            for _ in range(natoms):
                f.readline()
                line_no += 1

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extxyz", type=Path)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true",
                        help="Look up values but don't rewrite the file")
    args = parser.parse_args()

    extxyz_path: Path = args.extxyz
    if not extxyz_path.exists():
        print(f"File not found: {extxyz_path}", file=sys.stderr)
        sys.exit(1)

    # Phase 1: extract job paths (only frames missing num_electrons_scf)
    t0 = time.time()
    print(f"Phase 1: scanning {extxyz_path} for job paths ...")
    pairs = _extract_job_paths(extxyz_path)
    print(f"  Found {len(pairs)} frames needing backfill in {time.time() - t0:.1f}s")

    if not pairs:
        print("All frames already have num_electrons_scf -- nothing to do.")
        return

    # Phase 2: parallel lookup
    t1 = time.time()
    print(f"Phase 2: looking up num_electrons_scf ({args.workers} workers) ...")
    lookup: dict[str, int | None] = {}
    unique_paths = list({jp for _, jp in pairs})
    print(f"  {len(unique_paths)} unique job paths")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_get_num_electrons_scf, jp): jp
            for jp in unique_paths
        }
        done = 0
        missing = 0
        for fut in as_completed(futures):
            jp = futures[fut]
            val = fut.result()
            lookup[jp] = val
            done += 1
            if val is None:
                missing += 1
            if done % 10000 == 0:
                print(f"  {done}/{len(unique_paths)} looked up ...")

    found = len(unique_paths) - missing
    print(f"  Done in {time.time() - t1:.1f}s: "
          f"{found} found, {missing} missing")

    if args.dry_run:
        print("Dry run -- not rewriting file.")
        return

    # Phase 3: rewrite the file, inserting num_electrons_scf into comment lines
    t2 = time.time()
    out_path = extxyz_path.with_suffix(".tmp")
    print(f"Phase 3: rewriting to {out_path} ...")

    written = 0
    with open(extxyz_path) as fin, open(out_path, "w") as fout:
        while True:
            count_line = fin.readline()
            if not count_line:
                break
            natoms = int(count_line.strip())
            fout.write(count_line)

            comment_line = fin.readline()
            m = _JOB_PATH_RE.search(comment_line)
            if m:
                jp = m.group(1)
                val = lookup.get(jp)
                if val is not None:
                    insert = f" num_electrons_scf={val}"
                    comment_line = comment_line.rstrip("\n") + insert + "\n"
            fout.write(comment_line)

            for _ in range(natoms):
                fout.write(fin.readline())

            written += 1
            if written % 50000 == 0:
                print(f"  {written} frames written ...")

    print(f"  {written} frames written in {time.time() - t2:.1f}s")

    # Atomic rename
    bak_path = extxyz_path.with_suffix(".extxyz.pre_backfill.bak")
    extxyz_path.rename(bak_path)
    out_path.rename(extxyz_path)
    print(f"Done. Backup at {bak_path}")
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
