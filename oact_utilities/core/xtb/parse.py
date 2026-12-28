"""Normalize xtb property output into ``xtb_props.json`` (schema version 1).

GFN2-xTB results are read from ``xtbout.json`` (``read_xtbout_json``), g-xTB results from the
``charges`` file and the tables of ``xtb.out`` (``read_gxtb_output``); both produce the same
``XtbProps``.

Conventions, verified against xtb 6.7.1 on a neutral molecule, a cation and a radical:

- ``partial charges`` are Mulliken charges (e).
- ``atomic dipole moments`` are cumulative atomic dipoles (e*Bohr).
- ``atomic quadrupole moments`` are traceless cumulative atomic quadrupoles (e*Bohr^2), six
  components per atom in the order ``QUADRUPOLE_ORDER`` (packed lower triangle).
- ``dipole / a.u.`` is the molecular dipole xtb prints as "full":
  ``sum_i(q_i r_i + mu_i)`` with ``r`` in Bohr about the input origin.

``dipole_check_au`` stores the largest component of the difference between that sum and the
printed molecular dipole, so every job carries proof that units and signs were read correctly.
The difference is not zero for a correct read: xtb's printed charges and its printed dipole
agree only to the SCF convergence, and a charge error of ``dq`` per atom moves the sum by up to
``dq * sum_i|r_i - centroid|``. The limit therefore scales with the size of the structure
(``dipole_check_limit``, stored as ``dipole_check_limit_au``). Measured with GFN2 at xtb's
default accuracy on 83 complexes of 49-145 atoms: the difference is at most 1.5e-2 e*Bohr, which
is 1.2e-5 e per unit of ``sum_i|r_i - centroid|``; omitting the atomic dipoles, flipping their
sign or reading the coordinates in Angstrom gives a median of 6e-4 to 1e-3 e on the same
structures. A structure with no dipole passes any reading, so the check guards against a
systematic misread, not every single job.

Spin guard: without ``--uhf`` xtb picks the spin state itself, so an odd-electron structure
labelled as a singlet runs as a doublet and exits 0. Both readers compare the number of
unpaired electrons xtb reports with ``mult - 1`` and raise when they differ.

g-xTB (``xtb --gxtb --verbose --quadrupole``) uses the same quantities, units and component
order, checked on H2O, H3O+, OH, OH-, UF, UO2(2+) and UO2FCl: the dipole sum matches the printed
total to 2e-6 e*Bohr, and the atomic dipoles and quadrupoles of a rotated molecule equal the
rotated tensors to the printed precision. That precision is lower than the JSON route: charges
8 decimals (``charges`` file), atomic dipoles 6, atomic quadrupoles 4. The "total" row of the
g-xTB quadrupole table is not stored: its off-diagonal components do not rotate as a tensor
(they carry twice the charge and dipole contribution), so it is not a usable molecular
quadrupole.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from oact_utilities.core.preopt._common import max_atom_force, parse_xyz

SCHEMA_VERSION = 1
PROPS_FILE = "xtb_props.json"
BOHR_PER_ANGSTROM = 1.8897261246257702
QUADRUPOLE_ORDER = ("xx", "xy", "yy", "xz", "yz", "zz")
# Charge inconsistency (e) per Bohr of sum_i|r_i - centroid| above which the multipoles were
# not read the way this module assumes.
DIPOLE_CHECK_TOL_E = 1e-4


@dataclass
class XtbProps:
    """Per-structure xTB results, serialized to ``xtb_props.json``.

    Attributes:
        method: ``"gfn2"`` or ``"gxtb"``.
        xtb_version: Version reported by xtb.
        flags: xtb command-line flags.
        charge: Molecular charge.
        mult: Spin multiplicity (2S+1).
        natoms: Atom count.
        symbols: Element symbols, input order.
        energy_eh: Total energy (Hartree).
        homo_lumo_gap_ev: HOMO-LUMO gap (eV).
        charges_e: Mulliken charges (e), one per atom.
        atomic_dipoles_au: Cumulative atomic dipoles (e*Bohr), ``[N][3]``.
        atomic_quadrupoles_au: Traceless cumulative atomic quadrupoles (e*Bohr^2), ``[N][6]``
            in ``quadrupole_order``.
        molecular_dipole_au: Molecular dipole (e*Bohr), xtb's "full" row.
        dipole_check_au: ``max|sum_i(q_i r_i + mu_i) - molecular_dipole|`` (e*Bohr).
        dipole_check_limit_au: Size-scaled limit for ``dipole_check_au`` (e*Bohr); the job is
            failed above it.
        seconds: Wall time of the job (s).
        threads: OMP threads xtb ran with.
        gradient_eh_bohr: Gradient (Eh/Bohr), ``[N][3]``; None unless requested.
        quadrupole_order: Component order of ``atomic_quadrupoles_au``.
        schema_version: Layout version of this file.
    """

    method: str
    xtb_version: str
    flags: list[str]
    charge: int
    mult: int
    natoms: int
    symbols: list[str]
    energy_eh: float
    homo_lumo_gap_ev: float | None
    charges_e: list[float]
    atomic_dipoles_au: list[list[float]]
    atomic_quadrupoles_au: list[list[float]]
    molecular_dipole_au: list[float]
    dipole_check_au: float
    dipole_check_limit_au: float
    seconds: float | None = None
    threads: int | None = None
    gradient_eh_bohr: list[list[float]] | None = None
    quadrupole_order: list[str] = field(default_factory=lambda: list(QUADRUPOLE_ORDER))
    schema_version: int = SCHEMA_VERSION

    def write(self, job_dir: str | Path) -> Path:
        """Write ``xtb_props.json`` into ``job_dir`` (temp file + rename); return its path."""
        path = Path(job_dir) / PROPS_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1) + "\n")
        os.replace(tmp, path)
        return path

    @classmethod
    def read(cls, job_dir: str | Path) -> XtbProps | None:
        """Read ``xtb_props.json`` from ``job_dir``; None when absent or unreadable."""
        try:
            return cls(**json.loads((Path(job_dir) / PROPS_FILE).read_text()))
        except (OSError, ValueError, TypeError):
            return None


def dipole_check_limit(coords_bohr: np.ndarray) -> float:
    """Largest acceptable ``dipole_check_au`` (e*Bohr) for a structure.

    ``DIPOLE_CHECK_TOL_E`` times the summed distance of the atoms from their centroid (absolute
    Cartesian components, Bohr; at least 1 Bohr so a single atom still gets a limit).
    """
    extent = float(np.abs(coords_bohr - coords_bohr.mean(axis=0)).sum())
    return DIPOLE_CHECK_TOL_E * max(extent, 1.0)


def _check_spin(unpaired: float | None, mult: int) -> None:
    """Raise when xtb ran a different number of unpaired electrons than ``mult`` asks for."""
    if unpaired is not None and round(unpaired) != mult - 1:
        raise ValueError(
            f"xtb ran with {round(unpaired)} unpaired electron(s) but multiplicity {mult} "
            f"needs {mult - 1}: charge and multiplicity are inconsistent"
        )


def read_xtbout_json(
    path: str | Path,
    xyz: str,
    charge: int,
    mult: int,
    method: str = "gfn2",
    flags: list[str] | None = None,
    gradient: np.ndarray | None = None,
) -> XtbProps:
    """Build ``XtbProps`` from an ``xtbout.json`` and the geometry it was run on.

    Args:
        path: ``xtbout.json`` written by ``xtb --json``.
        xyz: The single-frame XYZ string xtb ran on (Angstrom); used for the dipole check.
        charge: Molecular charge.
        mult: Spin multiplicity (2S+1).
        method: Method key recorded in the props.
        flags: xtb flags recorded in the props.
        gradient: Optional ``(N, 3)`` gradient in Eh/Bohr.

    Raises:
        KeyError: a required key is missing (xtb build without multipole output).
        ValueError: per-atom arrays do not match the atom count, or xtb ran a spin state
            other than ``mult``.
    """
    raw: dict[str, Any] = json.loads(Path(path).read_text())
    _check_spin(raw.get("number of unpaired electrons"), mult)
    symbols, coords = parse_xyz(xyz)
    n = len(symbols)
    q = np.array(raw["partial charges"], dtype=float)
    mu = np.array(raw["atomic dipole moments"], dtype=float)
    theta = np.array(raw["atomic quadrupole moments"], dtype=float)
    dipole = np.array(raw["dipole / a.u."], dtype=float)
    if q.shape != (n,) or mu.shape != (n, 3) or theta.shape != (n, 6):
        raise ValueError(
            f"{path}: per-atom arrays {q.shape}, {mu.shape}, {theta.shape} "
            f"do not match {n} atoms"
        )
    r = coords * BOHR_PER_ANGSTROM
    rebuilt = (q[:, None] * r).sum(0) + mu.sum(0)
    gap = raw.get("HOMO-LUMO gap / eV")
    return XtbProps(
        method=method,
        xtb_version=str(raw.get("xtb version", "")),
        flags=list(flags or []),
        charge=charge,
        mult=mult,
        natoms=n,
        symbols=symbols,
        energy_eh=float(raw["total energy"]),
        homo_lumo_gap_ev=float(gap) if gap is not None else None,
        charges_e=q.tolist(),
        atomic_dipoles_au=mu.tolist(),
        atomic_quadrupoles_au=theta.tolist(),
        molecular_dipole_au=dipole.tolist(),
        dipole_check_au=float(np.abs(rebuilt - dipole).max()),
        dipole_check_limit_au=dipole_check_limit(r),
        gradient_eh_bohr=None if gradient is None else np.asarray(gradient).tolist(),
    )


def _atom_table(
    out: str, title: str, symbols: list[str], ncol: int
) -> tuple[np.ndarray, list[str]]:
    """Per-atom rows and the raw ``total`` row of an ``xtb.out`` table (last one printed).

    Rows read ``index Z symbol v1 .. v_ncol``; dashed lines and the header are skipped. The
    ``total`` row comes back as unparsed tokens: xtb prints asterisks in the quadrupole total
    of a charged structure far from the origin, and that row is not used.
    """
    start = out.rfind(title)
    if start < 0:
        raise ValueError(f"xtb.out has no {title!r} table")
    rows: list[list[float]] = []
    for line in out[start:].splitlines()[1:]:
        tokens = line.split()
        if not tokens or set(tokens[0]) == {"-"} or tokens[0] == "#":
            continue
        if tokens[0] == "total":
            if len(rows) != len(symbols):
                break
            return np.array(rows), tokens[1:]
        if (
            len(tokens) != 3 + ncol
            or len(rows) == len(symbols)
            or tokens[2] != symbols[len(rows)]
        ):
            break
        rows.append([float(t) for t in tokens[3:]])
    raise ValueError(
        f"xtb.out {title!r} table does not match the {len(symbols)} input atoms"
    )


def _summary_value(out: str, name: str, unit: str) -> float | None:
    found = re.findall(rf"::\s+{re.escape(name)}\s+(-?\d+\.\d+)\s+{unit}\s+::", out)
    return float(found[-1]) if found else None


def read_gxtb_output(
    workdir: str | Path,
    xyz: str,
    charge: int,
    mult: int,
    flags: list[str] | None = None,
    gradient: np.ndarray | None = None,
) -> XtbProps:
    """Build ``XtbProps`` from a finished ``xtb --gxtb --verbose --quadrupole`` run.

    Args:
        workdir: Directory holding ``xtb.out`` and the ``charges`` file.
        xyz: The single-frame XYZ string xtb ran on (Angstrom); used for the dipole check.
        charge: Molecular charge.
        mult: Spin multiplicity (2S+1).
        flags: xtb flags recorded in the props.
        gradient: Optional ``(N, 3)`` gradient in Eh/Bohr.

    Raises:
        OSError: ``xtb.out`` or ``charges`` is missing.
        ValueError: the energy or a table is missing or does not match the input atoms, or
            xtb ran a spin state other than ``mult``.
    """
    workdir = Path(workdir)
    out = (workdir / "xtb.out").read_text(errors="replace")
    unpaired = re.findall(r"number of unpaired electrons\s+(\S+) e", out)
    _check_spin(float(unpaired[-1]) if unpaired else None, mult)
    symbols, coords = parse_xyz(xyz)
    n = len(symbols)
    q = np.array((workdir / "charges").read_text().split(), dtype=float)
    if q.shape != (n,):
        raise ValueError(f"{workdir}/charges has {q.size} values for {n} atoms")
    mu, dipole_row = _atom_table(out, "Atomic dipole moments", symbols, 3)
    theta, _ = _atom_table(out, "Atomic quadrupole moments", symbols, 6)
    if len(dipole_row) != 3:
        raise ValueError(f"{workdir}/xtb.out has no readable molecular dipole")
    dipole = np.array(dipole_row, dtype=float)
    energy = _summary_value(out, "total energy", "Eh")
    if energy is None:
        raise ValueError(f"{workdir}/xtb.out has no total energy")
    version = re.search(r"xtb version (\S+(?: \([^)]*\))?)", out)
    r = coords * BOHR_PER_ANGSTROM
    rebuilt = (q[:, None] * r).sum(0) + mu.sum(0)
    return XtbProps(
        method="gxtb",
        xtb_version=version.group(1) if version else "",
        flags=list(flags or []),
        charge=charge,
        mult=mult,
        natoms=n,
        symbols=symbols,
        energy_eh=energy,
        homo_lumo_gap_ev=_summary_value(out, "HOMO-LUMO gap", "eV"),
        charges_e=q.tolist(),
        atomic_dipoles_au=mu.tolist(),
        atomic_quadrupoles_au=theta.tolist(),
        molecular_dipole_au=dipole.tolist(),
        dipole_check_au=float(np.abs(rebuilt - dipole).max()),
        dipole_check_limit_au=dipole_check_limit(r),
        gradient_eh_bohr=None if gradient is None else np.asarray(gradient).tolist(),
    )


def xtb_db_fields(job_dir: str | Path) -> dict[str, Any]:
    """Workflow-DB columns for an xTB job directory; ``{}`` when it has no ``xtb_props.json``.

    ``final_energy`` is Hartree, ``wall_time`` seconds. ``force_max`` (largest per-atom gradient
    norm, Eh/Bohr) is set only when the job ran with the gradient.
    """
    props = XtbProps.read(job_dir)
    if props is None:
        return {}
    fields: dict[str, Any] = {
        "engine": "xtb",
        "final_energy": props.energy_eh,
        "wall_time": props.seconds,
        "n_cores": props.threads,
    }
    if props.gradient_eh_bohr:
        fields["force_max"] = max_atom_force(np.array(props.gradient_eh_bohr))
    return fields
