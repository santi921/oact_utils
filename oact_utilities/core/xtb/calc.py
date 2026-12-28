"""One xtb single point with per-atom properties (GFN2-xTB or g-xTB).

Two methods, one binary (the g-xTB build of xtb 6.7.1 runs both):

- ``gfn2``: ``xtb --gfn 2 --json``; properties are read from ``xtbout.json``. Z = 1-86 without
  the lanthanides (4f in core, see ``gfn2_supported_elements``).
- ``gxtb``: ``xtb --gxtb --verbose --quadrupole``; ``--json`` writes no ``xtbout.json`` for
  g-xTB, so charges come from the ``charges`` file and the atomic dipoles and quadrupoles from
  the tables in ``xtb.out``. Z = 1-103, the only method here that covers actinides.

Carried over from the pre-optimizer (``core/preopt/gxtb.py``):

- Singlets run restricted (no ``--uhf``; any ``--uhf``, even 0, forces UHF); 2S+1 > 1 uses
  ``--uhf 2S``.
- xtb restarts from any ``xtbrestart`` in its working directory, so the directory is cleared
  first.
- If the SCF fails, the guess is seeded from an SCF at a higher electronic temperature and the
  single point is rerun at the default temperature from that density.

The SCF runs at xtb's default accuracy (no ``--acc``). A tighter ``--acc 0.01`` was tried and
dropped: on 211 actinide complexes it left 51 g-xTB jobs unconverged at 250 cycles and 14 of
those still unconverged at 1000, against 3 at the default. The price of the default is looser
convergence on those hard cases: where both converge, the tight energy is lower by a median of
1.0 mEh (up to 60 mEh) and per-atom charges differ by more than 0.01 e in 14 of 37 structures.
For GFN2 on 83 complexes of 49-145 atoms the two settings agree to 2e-4 mEh and 2.4e-5 e.
``accuracy`` remains available as an argument.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from oact_utilities.core.preopt._common import parse_xyz
from oact_utilities.core.preopt.elements import (
    check_elements,
    gfn2_supported_elements,
    gxtb_supported_elements,
)
from oact_utilities.core.preopt.gxtb import _run_xtb, xtb_version

XTBOUT_JSON = "xtbout.json"
CHARGES_FILE = "charges"
GXTB_QUADRUPOLE_TITLE = "Atomic quadrupole moments"


@dataclass(frozen=True)
class Method:
    """One xTB Hamiltonian the engine can run.

    Attributes:
        flags: xtb flags selecting the Hamiltonian.
        output_flags: xtb flags requesting the per-atom properties.
        label: Name used in messages.
        elements: Returns the element symbols the method covers.
    """

    flags: tuple[str, ...]
    output_flags: tuple[str, ...]
    label: str
    elements: Callable[[], frozenset[str]]


METHODS: dict[str, Method] = {
    "gfn2": Method(("--gfn", "2"), ("--json",), "GFN2-xTB", gfn2_supported_elements),
    "gxtb": Method(
        ("--gxtb",), ("--verbose", "--quadrupole"), "g-xTB", gxtb_supported_elements
    ),
}
# GFN2 prints "Self consistent charge iterator did not converge"; g-xTB "SCF not converged".
_SCF_FAIL_TEXT = ("did not converge", "SCF not converged")


@dataclass
class XtbRun:
    """A finished xtb single point.

    Attributes:
        workdir: Directory holding the raw xtb files (``xtbout.json``, ``xtb.out``, ...).
        method: Key of ``METHODS``.
        flags: xtb command-line flags of the final run.
        xtb_version: Version line reported by the binary.
        threads: OMP threads xtb ran with.
        detail: Provenance notes (for example the SCF seeding fallback).
    """

    workdir: Path
    method: str
    flags: list[str] = field(default_factory=list)
    xtb_version: str = ""
    threads: int = 1
    detail: str = ""


def _read_out(workdir: Path) -> str:
    try:
        return (workdir / "xtb.out").read_text(errors="replace")
    except OSError:
        return ""


def _scf_failed(workdir: Path) -> bool:
    out = _read_out(workdir)
    return any(text in out for text in _SCF_FAIL_TEXT)


def _missing_output(workdir: Path, method: str) -> str:
    """Name of the property output a finished run should have left behind, or ``""``."""
    if method == "gxtb":
        if not (workdir / CHARGES_FILE).is_file():
            return CHARGES_FILE
        if GXTB_QUADRUPOLE_TITLE not in _read_out(workdir):
            return "the atomic quadrupole table in xtb.out"
        return ""
    return "" if (workdir / XTBOUT_JSON).is_file() else XTBOUT_JSON


def xtb_error_reason(workdir: Path) -> str:
    """Root cause from xtb's error summary in ``xtb.out`` (its ``-1- <message>`` line), or ``""``."""
    causes = re.findall(r"^\s*-1- (.+)$", _read_out(workdir), flags=re.MULTILINE)
    return causes[-1].strip() if causes else ""


def _run(
    xtb_path: str,
    xyz: str,
    workdir: Path,
    flags: list[str],
    env: dict[str, str],
    timeout: float | None,
    restart: Path | None = None,
) -> None:
    """``_run_xtb`` with xtb's own error message in place of the stderr backtrace."""
    try:
        _run_xtb(xtb_path, xyz, workdir, flags, env, timeout, restart)
    except RuntimeError as exc:
        reason = xtb_error_reason(workdir)
        if reason:
            raise type(exc)(f"xtb: {reason}") from exc
        raise


def run_xtb_singlepoint(
    xyz: str,
    charge: int,
    mult: int,
    workdir: str | Path,
    xtb_path: str = "xtb",
    method: str = "gfn2",
    threads: int = 1,
    timeout: float | None = None,
    scf_iterations: int = 250,
    grad: bool = False,
    seed_etemp: float = 3000.0,
    accuracy: float | None = None,
) -> XtbRun:
    """Run one xtb single point and leave its property output in ``workdir``.

    ``gfn2`` leaves ``xtbout.json``; ``gxtb`` leaves ``charges`` and the multipole tables in
    ``xtb.out``.

    Args:
        xyz: Single-frame XYZ string.
        charge: Molecular charge.
        mult: Spin multiplicity (2S+1).
        workdir: Directory for the raw xtb files; any existing contents are deleted first.
        xtb_path: xtb executable.
        method: Key of ``METHODS``: ``"gfn2"`` or ``"gxtb"``.
        threads: OMP threads for xtb.
        timeout: Seconds allowed per xtb call; None for no limit.
        scf_iterations: SCF iteration cap passed to xtb (xtb default: 250).
        grad: Also write the gradient (``in.engrad``).
        seed_etemp: Electronic temperature (K) of the guess-seeding SCF used after a failed SCF.
        accuracy: xtb ``--acc`` (SCF convergence multiplier); None keeps xtb's default of 1.0.

    Returns:
        The ``XtbRun`` record.

    Raises:
        ValueError: unknown ``method``.
        UnsupportedElementsError: an element outside the method's coverage.
        RuntimeError: xtb failed (``SCFNotConverged`` when the seeded rerun also failed).
    """
    if method not in METHODS:
        raise ValueError(
            f"unknown xtb method {method!r}; choose from {sorted(METHODS)}"
        )
    spec = METHODS[method]
    symbols, _ = parse_xyz(xyz)
    check_elements(symbols, spec.elements(), spec.label)

    workdir = Path(workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    env = os.environ | {
        "OMP_NUM_THREADS": f"{threads},1",
        "OMP_MAX_ACTIVE_LEVELS": "1",
        "OMP_STACKSIZE": "4G",
    }
    base = [*spec.flags, "--chrg", str(charge), "--iterations", str(scf_iterations)]
    if accuracy is not None:
        base += ["--acc", f"{accuracy:g}"]
    if mult > 1:
        base += ["--uhf", str(mult - 1)]
    flags = base + list(spec.output_flags) + (["--grad"] if grad else [])
    run = XtbRun(workdir, method, flags, xtb_version(xtb_path), threads)

    try:
        _run(xtb_path, xyz, workdir, flags, env, timeout)
    except RuntimeError:
        if not _scf_failed(workdir):
            raise
        seed_dir = workdir / "scf_seed"
        seed_flags = base + ["--etemp", f"{seed_etemp:g}"]
        _run(xtb_path, xyz, seed_dir, seed_flags, env, timeout)
        for name in (XTBOUT_JSON, CHARGES_FILE):
            (workdir / name).unlink(missing_ok=True)
        _run(xtb_path, xyz, workdir, flags, env, timeout, seed_dir / "xtbrestart")
        run.detail = f"scf_seed etemp {seed_etemp:g} K"
    missing = _missing_output(workdir, method)
    if missing:
        raise RuntimeError(f"xtb finished without writing {missing}")
    return run
