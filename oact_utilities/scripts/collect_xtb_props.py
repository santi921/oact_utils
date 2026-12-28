"""Collect per-atom xTB properties from an ``--engine xtb`` campaign into one table.

One row per atom of every completed job, read from each job directory's ``xtb_props.json``:
Mulliken charge, cumulative atomic dipole (3) and traceless atomic quadrupole (6), plus the
per-structure energy, gap, dipole check and xtb version repeated on each row.

Usage:
    python oact_utilities/scripts/collect_xtb_props.py evals_xtb.db jobs_xtb/ -o props.parquet

Units: charges in e, dipoles in e*Bohr, quadrupoles in e*Bohr^2, energy in Hartree, gap in eV.
The output format follows the suffix of ``-o``: ``.parquet`` (needs pyarrow) or ``.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from ase.data import atomic_numbers

from oact_utilities.core.xtb.parse import QUADRUPOLE_ORDER, XtbProps
from oact_utilities.workflows.architector_workflow import ArchitectorWorkflow, JobStatus


def resolve_job_dir(
    stored: str | None, root_dir: Path, reroot: bool = False
) -> Path | None:
    """Job directory for a row: the stored path, or ``<root_dir>/<basename>`` when it moved."""
    if not stored:
        return None
    path = Path(stored)
    if reroot or not path.is_dir():
        path = root_dir / path.name
    return path if path.is_dir() else None


def atom_rows(props: XtbProps, job_id: int, orig_index: int) -> list[dict]:
    """Per-atom rows for one structure."""
    shared = {
        "orig_index": orig_index,
        "job_id": job_id,
        "natoms": props.natoms,
        "charge": props.charge,
        "mult": props.mult,
        "energy_eh": props.energy_eh,
        "homo_lumo_gap_ev": props.homo_lumo_gap_ev,
        "dipole_check_au": props.dipole_check_au,
        "dipole_check_limit_au": props.dipole_check_limit_au,
        "method": props.method,
        "xtb_version": props.xtb_version,
    }
    rows = []
    for i, symbol in enumerate(props.symbols):
        row = {
            **shared,
            "atom_index": i,
            "symbol": symbol,
            "z": atomic_numbers[symbol],
            "charge_e": props.charges_e[i],
        }
        for axis, value in zip("xyz", props.atomic_dipoles_au[i]):
            row[f"dipole_{axis}_au"] = value
        for comp, value in zip(QUADRUPOLE_ORDER, props.atomic_quadrupoles_au[i]):
            row[f"quadrupole_{comp}_au"] = value
        rows.append(row)
    return rows


def collect(
    db_path: str | Path, root_dir: str | Path, reroot: bool = False
) -> pd.DataFrame:
    """Build the per-atom table for every completed row of ``db_path``.

    Args:
        db_path: Workflow database of an ``--engine xtb`` campaign.
        root_dir: Job root, used when a stored ``job_dir`` no longer exists.
        reroot: Always resolve job directories as ``<root_dir>/<basename>``.

    Returns:
        One row per atom. Completed rows without a readable ``xtb_props.json`` are reported
        on stderr and left out.
    """
    root_dir = Path(root_dir)
    rows: list[dict] = []
    missing: list[int] = []
    with ArchitectorWorkflow(db_path) as workflow:
        jobs = workflow.get_jobs_by_status(JobStatus.COMPLETED)
    for job in jobs:
        job_dir = resolve_job_dir(job.job_dir, root_dir, reroot)
        props = XtbProps.read(job_dir) if job_dir else None
        if props is None:
            missing.append(job.id)
            continue
        rows.extend(atom_rows(props, job.id, job.orig_index))
    print(
        f"{len(jobs) - len(missing)} of {len(jobs)} completed jobs collected, "
        f"{len(rows)} atom rows"
    )
    if missing:
        print(
            f"Warning: {len(missing)} completed jobs have no readable xtb_props.json "
            f"(job ids: {missing[:10]}{' ...' if len(missing) > 10 else ''})",
            file=sys.stderr,
        )
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("db_path", help="Workflow database of an --engine xtb campaign")
    parser.add_argument("root_dir", help="Job root directory")
    parser.add_argument(
        "-o", "--output", required=True, help="Output table (.parquet or .csv)"
    )
    parser.add_argument(
        "--reroot",
        action="store_true",
        help="Resolve every job to <root_dir>/<basename> instead of its stored job_dir",
    )
    args = parser.parse_args()

    out = Path(args.output)
    if out.suffix not in {".parquet", ".csv"}:
        parser.error("-o must end in .parquet or .csv")
    table = collect(args.db_path, args.root_dir, reroot=args.reroot)
    if out.suffix == ".parquet":
        table.to_parquet(out, index=False)
    else:
        table.to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
