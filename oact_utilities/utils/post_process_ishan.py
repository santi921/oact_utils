"""Reusable helpers for post-processing ORCA job directories.

Provides parsers for orca.engrad, orca.inp, orca.property.txt, and ORCA
output files. Builds ASE Atoms objects with energy, forces, populations,
and quality-check metadata for extended XYZ output.

All heavy parsing uses grep/sed/tail subprocess calls to avoid reading
multi-million-line orca.out files in Python.

Units in output:
    energy   : eV  (converted from Hartree)
    forces   : eV/Angstrom  (converted from Eh/Bohr, sign-flipped from gradient)
    positions: Angstrom  (converted from Bohr)
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from oact_utilities.utils.analysis import get_engrad
from oact_utilities.utils.create import fetch_actinides

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HARTREE_TO_EV: float = 27.211386245988
_BOHR_TO_ANG: float = 0.529177210903
_FORCE_CONVERSION: float = _HARTREE_TO_EV / _BOHR_TO_ANG  # Eh/Bohr -> eV/Ang

try:
    from periodictable import elements as _pt_elements

    _Z_TO_SYMBOL: dict[int, str] = {el.number: el.symbol for el in _pt_elements}
except ImportError:
    _Z_TO_SYMBOL = {}

_ACTINIDE_SET: set[str] = set(fetch_actinides())

_DENSA_RE = re.compile(r"&DENSA\s+\[&Type\s+\"Double\"\]\s+([\d.eE+\-]+)")
_DENSB_RE = re.compile(r"&DENSB\s+\[&Type\s+\"Double\"\]\s+([\d.eE+\-]+)")
_NELEC_RE = re.compile(r"&NumOfElectrons\s+\[&Type\s+\"Integer\"\]\s+(\d+)")
_S2_RE = re.compile(r"Expectation value of <S\*\*2>\s+:\s+(-?[\d.]+)")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a named logger with a timestamped StreamHandler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Per-job helpers
# ---------------------------------------------------------------------------


def _z_to_symbol(z: int) -> str:
    return _Z_TO_SYMBOL.get(z, f"Z{z}")


def _parse_charge_spin(inp_path: Path) -> tuple[int, int]:
    """Extract charge and spin multiplicity from an ORCA input file.

    Reads the ``* xyz charge spin`` (or ``*xyz charge spin``) coordinate block
    header. Raises ValueError if not found.

    Args:
        inp_path: Path to orca.inp.

    Returns:
        Tuple of (charge, spin_multiplicity).
    """
    with open(inp_path) as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("* xyz"):
                parts = stripped.split()
                return int(parts[2]), int(parts[3])
            if stripped.startswith("*xyz"):
                parts = stripped.split()
                return int(parts[1]), int(parts[2])
    raise ValueError(f"No '* xyz charge spin' block found in {inp_path}")


def _find_out_file(job_dir: Path) -> Path | None:
    """Return the primary ORCA output file in job_dir, or None."""
    candidate = job_dir / "orca.out"
    if candidate.exists():
        return candidate
    matches = list(job_dir.glob("*.out"))
    primary = [m for m in matches if "atom" not in m.name]
    return primary[0] if primary else None


def _find_engrad(job_dir: Path) -> Path | None:
    """Return the engrad file in job_dir, or None."""
    candidate = job_dir / "orca.engrad"
    if candidate.exists():
        return candidate
    matches = list(job_dir.glob("*.engrad"))
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# orca.property.txt parser (small file, ~1k lines)
# ---------------------------------------------------------------------------


def _parse_property_txt(job_dir: Path) -> dict | None:
    """Parse orca.property.txt for integrated densities and SCF electron count.

    Small file (~1k lines), much faster than reading orca.out.
    """
    path = job_dir / "orca.property.txt"
    if not path.exists():
        return None

    alpha = None
    beta = None
    num_electrons_scf = None
    try:
        with open(path) as f:
            for line in f:
                if alpha is None:
                    m = _DENSA_RE.search(line)
                    if m:
                        alpha = float(m.group(1))
                if beta is None:
                    m = _DENSB_RE.search(line)
                    if m:
                        beta = float(m.group(1))
                if num_electrons_scf is None:
                    m = _NELEC_RE.search(line)
                    if m:
                        num_electrons_scf = int(m.group(1))
                if (alpha is not None and beta is not None
                        and num_electrons_scf is not None):
                    break
    except OSError:
        return None

    result: dict = {}
    if alpha is not None and beta is not None:
        result["integrated_densities"] = [alpha, beta, alpha + beta]
    if num_electrons_scf is not None:
        result["num_electrons_scf"] = num_electrons_scf
    return result if result else None


# ---------------------------------------------------------------------------
# Subprocess-based orca.out parsers (grep/sed/tail)
# ---------------------------------------------------------------------------


def _grep_terminated(out_path: Path) -> bool:
    """Check termination from last 10 lines."""
    try:
        r = subprocess.run(
            ["tail", "-10", str(out_path)],
            capture_output=True, text=True, timeout=10,
        )
        return "ORCA TERMINATED NORMALLY" in r.stdout
    except subprocess.TimeoutExpired:
        return False


def _grep_scf_count(out_path: Path) -> int | None:
    """Count SCF convergence cycles via grep -c."""
    try:
        r = subprocess.run(
            ["grep", "-c", "SCF CONVERGED AFTER", str(out_path)],
            capture_output=True, text=True, timeout=30,
        )
        count = int(r.stdout.strip())
        return count if count > 0 else None
    except (subprocess.TimeoutExpired, ValueError):
        return None


def _grep_mulliken(out_path: Path) -> dict | None:
    """Parse mulliken/loewdin populations via grep -n + sed.

    grep finds the exact line numbers of the headers, sed extracts just
    those regions. Works on any file size.
    """
    try:
        r = subprocess.run(
            ["grep", "-n", "ATOMIC CHARGES AND SPIN POPULATIONS", str(out_path)],
            capture_output=True, text=True, timeout=30,
        )
        if not r.stdout.strip():
            return None
    except subprocess.TimeoutExpired:
        return None

    mulliken_line = None
    loewdin_line = None
    for gl in r.stdout.strip().splitlines():
        num = int(gl.split(":")[0])
        if "MULLIKEN" in gl:
            mulliken_line = num
        elif "LOEWDIN" in gl:
            loewdin_line = num

    if mulliken_line is None and loewdin_line is None:
        return None

    all_text = ""
    for line_num in (mulliken_line, loewdin_line):
        if line_num is None:
            continue
        try:
            r = subprocess.run(
                ["sed", "-n", f"{line_num},{line_num + 500}p", str(out_path)],
                capture_output=True, text=True, timeout=30,
            )
            all_text += r.stdout
        except subprocess.TimeoutExpired:
            pass

    if not all_text:
        return None

    lines = all_text.splitlines()
    result: dict = {
        "mulliken_charges": [], "mulliken_spins": [],
        "loewdin_charges": [], "loewdin_spins": [],
        "elements": [], "indices": [],
    }

    for analysis_type in ("MULLIKEN", "LOEWDIN"):
        header = f"{analysis_type} ATOMIC CHARGES AND SPIN POPULATIONS"
        for i, line in enumerate(lines):
            if header in line:
                temp_indices: list[int] = []
                temp_elements: list[str] = []
                temp_charges: list[float] = []
                temp_spins: list[float] = []
                for data_line in lines[i + 2:]:
                    if data_line.startswith("Sum of"):
                        break
                    stripped = data_line.strip()
                    if not stripped or stripped.startswith("-"):
                        continue
                    parts = stripped.split()
                    if len(parts) < 4:
                        continue
                    try:
                        idx = int(parts[0])
                        if parts[1].endswith(":"):
                            elem = parts[1].rstrip(":")
                            charge = float(parts[2])
                            spin = float(parts[3])
                        elif len(parts) >= 5 and parts[2] == ":":
                            elem = parts[1]
                            charge = float(parts[3])
                            spin = float(parts[4])
                        else:
                            continue
                        temp_indices.append(idx)
                        temp_elements.append(elem)
                        temp_charges.append(charge)
                        temp_spins.append(spin)
                    except (ValueError, IndexError):
                        pass
                if analysis_type == "MULLIKEN" and temp_charges:
                    result["mulliken_charges"] = temp_charges
                    result["mulliken_spins"] = temp_spins
                    result["elements"] = temp_elements
                    result["indices"] = temp_indices
                elif analysis_type == "LOEWDIN" and temp_charges:
                    result["loewdin_charges"] = temp_charges
                    result["loewdin_spins"] = temp_spins
                    if not result["elements"]:
                        result["elements"] = temp_elements
                        result["indices"] = temp_indices
                break

    if not result["mulliken_charges"] and not result["loewdin_charges"]:
        return None
    return result


def _grep_qc_fields(out_path: Path) -> dict:
    """Extract S^2, integrated densities, and num_electrons_scf with a single grep."""
    qc: dict = {}
    try:
        r = subprocess.run(
            ["grep", "-E",
             r"Expectation value of <S\*\*2>|N\(Alpha\)|N\(Beta\)|N\(Total\)|Number of Electrons\s+NEL",
             str(out_path)],
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return qc

    n_alpha = None
    n_beta = None
    n_total = None
    for line in r.stdout.splitlines():
        if "Expectation value of <S**2>" in line:
            m = _S2_RE.search(line)
            if m:
                qc["s_squared_expectation"] = float(m.group(1))
        elif "N(Alpha)" in line:
            parts = line.split(":")
            if len(parts) >= 2:
                try:
                    n_alpha = float(parts[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
        elif "N(Beta)" in line:
            parts = line.split(":")
            if len(parts) >= 2:
                try:
                    n_beta = float(parts[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
        elif "N(Total)" in line:
            parts = line.split(":")
            if len(parts) >= 2:
                try:
                    n_total = float(parts[1].strip().split()[0])
                except (ValueError, IndexError):
                    pass
        elif "Number of Electrons" in line and "NEL" in line:
            parts = line.split()
            for part in reversed(parts):
                try:
                    qc["num_electrons_scf"] = int(part)
                    break
                except ValueError:
                    continue

    if n_alpha is not None and n_beta is not None:
        total = n_total if n_total is not None else n_alpha + n_beta
        qc["integrated_densities"] = [n_alpha, n_beta, total]

    return qc


def _grep_homo_lumo(out_path: Path) -> list[float] | None:
    """Extract HOMO-LUMO gap via grep -n + sed. Works on any file size."""
    try:
        r = subprocess.run(
            ["grep", "-n", "ORBITAL ENERGIES", str(out_path)],
            capture_output=True, text=True, timeout=30,
        )
        if not r.stdout.strip():
            return None
    except subprocess.TimeoutExpired:
        return None

    first_line = r.stdout.strip().splitlines()[0]
    start = int(first_line.split(":")[0])

    try:
        r = subprocess.run(
            ["sed", "-n", f"{start},{start + 2000}p", str(out_path)],
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return None

    lines = r.stdout.splitlines()
    in_section = False
    current_spin_channel = None
    last_occ_energy: float | None = None
    first_virt_energy: float | None = None
    spin_gaps: list[float] = []

    for line in lines:
        if "ORBITAL ENERGIES" in line and not in_section:
            in_section = True
            continue
        if not in_section:
            continue

        if "SPIN UP ORBITALS" in line:
            if last_occ_energy is not None and first_virt_energy is not None:
                spin_gaps.append(first_virt_energy - last_occ_energy)
            last_occ_energy = None
            first_virt_energy = None
            current_spin_channel = "up"
            continue
        if "SPIN DOWN ORBITALS" in line:
            if last_occ_energy is not None and first_virt_energy is not None:
                spin_gaps.append(first_virt_energy - last_occ_energy)
            last_occ_energy = None
            first_virt_energy = None
            current_spin_channel = "down"
            continue

        stripped = line.strip()
        if current_spin_channel and (
            stripped.startswith("MULLIKEN")
            or stripped.startswith("LOEWDIN")
            or (stripped == "" and last_occ_energy is not None)
        ):
            if last_occ_energy is not None and first_virt_energy is not None:
                spin_gaps.append(first_virt_energy - last_occ_energy)
            in_section = False
            break

        parts = line.split()
        if len(parts) >= 4 and current_spin_channel is not None:
            try:
                occ = float(parts[1])
                energy_ev = float(parts[3])
                if occ > 0.5:
                    last_occ_energy = energy_ev
                    first_virt_energy = None
                elif first_virt_energy is None:
                    first_virt_energy = energy_ev
            except (ValueError, IndexError):
                pass

    if in_section and last_occ_energy is not None and first_virt_energy is not None:
        spin_gaps.append(first_virt_energy - last_occ_energy)

    return spin_gaps if spin_gaps else None


# ---------------------------------------------------------------------------
# Fast paths: extract from existing per-job JSON before falling back to grep
# ---------------------------------------------------------------------------


def _parse_keyed_populations(
    keyed: dict[str, float],
) -> tuple[list[int], list[str], list[float]]:
    """Convert ``{"1_Th": 0.36, "2_C": -0.40, ...}`` to parallel arrays."""
    indices: list[int] = []
    elements: list[str] = []
    values: list[float] = []
    for key in keyed:
        idx_str, elem = key.split("_", 1)
        indices.append(int(idx_str))
        elements.append(elem)
        values.append(keyed[key])
    return indices, elements, values


def _from_generator_metrics(job_dir: Path) -> dict | None:
    """Try to build metrics from generator_metrics.json (has everything)."""
    path = job_dir / "generator_metrics.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            gm = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    if not gm.get("scf_converged", False) and not gm.get("final_energy_eh"):
        return None

    mc_keyed = gm.get("mulliken_charges")
    ms_keyed = gm.get("mulliken_spins")
    if not mc_keyed or not isinstance(mc_keyed, dict):
        return None

    indices, elements, mc_vals = _parse_keyed_populations(mc_keyed)
    mulliken: dict = {
        "mulliken_charges": mc_vals,
        "elements": elements,
        "indices": indices,
    }
    if ms_keyed and isinstance(ms_keyed, dict):
        _, _, ms_vals = _parse_keyed_populations(ms_keyed)
        mulliken["mulliken_spins"] = ms_vals

    lc_keyed = gm.get("loewdin_charges")
    if lc_keyed and isinstance(lc_keyed, dict):
        _, _, lc_vals = _parse_keyed_populations(lc_keyed)
        mulliken["loewdin_charges"] = lc_vals
    ls_keyed = gm.get("loewdin_spins")
    if ls_keyed and isinstance(ls_keyed, dict):
        _, _, ls_vals = _parse_keyed_populations(ls_keyed)
        mulliken["loewdin_spins"] = ls_vals

    metrics: dict = {
        "termination_status": 1,
        "success": True,
        "scf_steps": gm.get("scf_cycles"),
        "mulliken_population": mulliken,
    }

    n_alpha = gm.get("n_alpha")
    n_beta = gm.get("n_beta")
    if n_alpha is not None and n_beta is not None:
        n_total = gm.get("n_total", n_alpha + n_beta)
        metrics["integrated_densities"] = [n_alpha, n_beta, n_total]

    if "s_squared" in gm:
        metrics["s_squared_expectation"] = gm["s_squared"]

    if "num_electrons_scf" in gm:
        metrics["num_electrons_scf"] = gm["num_electrons_scf"]

    homo = gm.get("homo_ev")
    lumo = gm.get("lumo_ev")
    if homo is not None and lumo is not None:
        metrics["homo_lumo_gap"] = [lumo - homo]

    return metrics


def _from_orca_metrics(job_dir: Path) -> dict | None:
    """Try to build metrics from orca_metrics.json (has most fields).

    Missing fields (integrated_densities, s_squared, homo_lumo_gap) are
    filled from orca.property.txt and targeted greps.
    """
    path = job_dir / "orca_metrics.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            om = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    if not om.get("success"):
        return None

    mulliken = om.get("mulliken_population")
    if not mulliken or not mulliken.get("mulliken_charges"):
        return None

    metrics: dict = {
        "termination_status": om.get("termination_status", 1),
        "success": True,
        "scf_steps": om.get("scf_steps"),
        "mulliken_population": mulliken,
    }

    prop_data = _parse_property_txt(job_dir)
    if prop_data:
        if "integrated_densities" in prop_data:
            metrics["integrated_densities"] = prop_data["integrated_densities"]
        if "num_electrons_scf" in prop_data:
            metrics["num_electrons_scf"] = prop_data["num_electrons_scf"]

    out_file = _find_out_file(job_dir)
    if out_file is not None:
        grep_qc = _grep_qc_fields(out_file)
        if "integrated_densities" not in metrics and "integrated_densities" in grep_qc:
            metrics["integrated_densities"] = grep_qc["integrated_densities"]
        if "s_squared_expectation" in grep_qc:
            metrics["s_squared_expectation"] = grep_qc["s_squared_expectation"]
        if "num_electrons_scf" not in metrics and "num_electrons_scf" in grep_qc:
            metrics["num_electrons_scf"] = grep_qc["num_electrons_scf"]

        if "homo_lumo_gap" not in metrics:
            homo_lumo = _grep_homo_lumo(out_file)
            if homo_lumo:
                metrics["homo_lumo_gap"] = homo_lumo

    return metrics


# ---------------------------------------------------------------------------
# Combined metrics builder
# ---------------------------------------------------------------------------


def _build_metrics(job_dir: Path) -> dict:
    """Build a single metrics dict for one job.

    Tries fast paths first (generator_metrics.json, orca_metrics.json),
    then falls back to full orca.out subprocess parsing.
    """
    # Fast path 1: generator_metrics.json has everything
    result = _from_generator_metrics(job_dir)
    if result is not None:
        return result

    # Fast path 2: orca_metrics.json + targeted greps for missing fields
    result = _from_orca_metrics(job_dir)
    if result is not None:
        return result

    # Slow path: full orca.out parsing via subprocesses
    out_file = _find_out_file(job_dir)
    if out_file is None:
        return {"termination_status": 0, "success": False}

    success = _grep_terminated(out_file)
    metrics: dict = {
        "termination_status": 1 if success else 0,
        "success": success,
    }

    if not success:
        return metrics

    metrics["scf_steps"] = _grep_scf_count(out_file)
    metrics["mulliken_population"] = _grep_mulliken(out_file)

    prop_data = _parse_property_txt(job_dir)
    grep_qc = _grep_qc_fields(out_file)

    if prop_data and "integrated_densities" in prop_data:
        metrics["integrated_densities"] = prop_data["integrated_densities"]
    elif "integrated_densities" in grep_qc:
        metrics["integrated_densities"] = grep_qc["integrated_densities"]

    if prop_data and "num_electrons_scf" in prop_data:
        metrics["num_electrons_scf"] = prop_data["num_electrons_scf"]
    elif "num_electrons_scf" in grep_qc:
        metrics["num_electrons_scf"] = grep_qc["num_electrons_scf"]

    if "s_squared_expectation" in grep_qc:
        metrics["s_squared_expectation"] = grep_qc["s_squared_expectation"]

    homo_lumo = _grep_homo_lumo(out_file)
    if homo_lumo:
        metrics["homo_lumo_gap"] = homo_lumo

    return metrics


# ---------------------------------------------------------------------------
# ASE Atoms builder
# ---------------------------------------------------------------------------


def _build_atoms(
    engrad_data: dict,
    charge: int,
    spin: int,
    job_id: str,
    mulliken_data: dict | None = None,
    scf_steps: int | None = None,
    qc_fields: dict | None = None,
) -> Atoms:
    """Construct an ASE Atoms object with a SinglePointCalculator attached.

    Args:
        engrad_data: Dict returned by ``get_engrad()``.
        charge: Molecular charge.
        spin: Spin multiplicity (2S+1).
        job_id: Directory name used as identifier (e.g. "job_13").
        mulliken_data: Mulliken/Loewdin population dict or None.
        scf_steps: Total SCF iterations or None.
        qc_fields: Quality-check metadata dict or None. Expected keys:
            integrated_densities, s_squared_expectation, warnings,
            homo_lumo_gap, num_electrons_total, num_electrons_scf.

    Returns:
        ASE Atoms with energy, forces, actinide_mask, charge, spin, job_id,
        fmax, num_electrons_total, num_electrons_scf, and quality-check fields set.
    """
    atomic_numbers: list[int] = engrad_data["elements"]
    coords_bohr: list[list[float]] = engrad_data["coords_bohr"]
    gradient_flat: list[float] = engrad_data["gradient_Eh_per_bohr"]
    energy_eh: float = engrad_data["total_energy_Eh"]

    natoms = len(atomic_numbers)
    positions_ang = np.array(coords_bohr) * _BOHR_TO_ANG  # (N, 3) Angstrom
    gradient_arr = np.array(gradient_flat).reshape(natoms, 3)  # Eh/Bohr
    forces_ev_ang = -gradient_arr * _FORCE_CONVERSION  # eV/Angstrom

    symbols = [_z_to_symbol(z) for z in atomic_numbers]
    actinide_mask = np.array(
        [1 if sym in _ACTINIDE_SET else 0 for sym in symbols], dtype=np.int8
    )

    atoms = Atoms(
        symbols=symbols,
        positions=positions_ang,
        pbc=False,
    )

    calc = SinglePointCalculator(
        atoms,
        energy=energy_eh * _HARTREE_TO_EV,
        forces=forces_ev_ang,
    )
    atoms.calc = calc

    # Frame-level metadata stored in atoms.info (written to extxyz comment line)
    atoms.info["charge"] = charge
    atoms.info["spin"] = spin
    atoms.info["job_id"] = job_id
    atoms.info["fmax"] = float(np.max(np.linalg.norm(forces_ev_ang, axis=1)))
    atoms.info["num_electrons_total"] = int(sum(atomic_numbers)) - charge

    # Per-atom array stored in atoms.arrays (written as extxyz per-atom column)
    atoms.arrays["actinide_mask"] = actinide_mask

    if mulliken_data is not None:
        mc = mulliken_data.get("mulliken_charges")
        ms = mulliken_data.get("mulliken_spins")
        lc = mulliken_data.get("loewdin_charges")
        ls = mulliken_data.get("loewdin_spins")
        if mc and len(mc) == natoms:
            atoms.arrays["mulliken_charges"] = np.array(mc, dtype=np.float64)
        if ms and len(ms) == natoms:
            atoms.arrays["mulliken_spins"] = np.array(ms, dtype=np.float64)
        if lc and len(lc) == natoms:
            atoms.arrays["loewdin_charges"] = np.array(lc, dtype=np.float64)
        if ls and len(ls) == natoms:
            atoms.arrays["loewdin_spins"] = np.array(ls, dtype=np.float64)

    if scf_steps is not None:
        atoms.info["scf_steps"] = scf_steps

    # Quality-check fields
    if qc_fields is not None:
        if "integrated_densities" in qc_fields:
            atoms.info["integrated_densities"] = qc_fields["integrated_densities"]
        if "s_squared_expectation" in qc_fields:
            atoms.info["s_squared_expectation"] = qc_fields["s_squared_expectation"]
        if "warnings" in qc_fields:
            atoms.info["warnings"] = qc_fields["warnings"]
        if "homo_lumo_gap" in qc_fields:
            atoms.info["homo_lumo_gap"] = qc_fields["homo_lumo_gap"]
        if "num_electrons_scf" in qc_fields:
            atoms.info["num_electrons_scf"] = qc_fields["num_electrons_scf"]

    return atoms


# ---------------------------------------------------------------------------
# Main per-job entry point
# ---------------------------------------------------------------------------


def parse_job_dir(
    job_dir: Path,
    logger: logging.Logger | None = None,
) -> tuple[Atoms | None, str | None]:
    """Parse one ORCA job directory and return an ASE Atoms object.

    Builds metrics directly from per-job files (generator_metrics.json,
    orca_metrics.json, or orca.out via grep). Always reads orca.engrad
    (positions/forces) and orca.inp (charge/spin) from the job directory.

    Args:
        job_dir: Path to a single job directory.
        logger: Optional logger for debug messages.

    Returns:
        Tuple of (atoms, failure_reason). atoms is None on failure.
    """

    def _dbg(msg: str, *args: object) -> None:
        if logger:
            logger.debug(f"{job_dir.name}: {msg}", *args)

    # 1. Check engrad first -- without it we can't build a frame
    engrad_path = _find_engrad(job_dir)
    if engrad_path is None:
        _dbg("no .engrad file")
        return None, "no_engrad"

    # 2. Build metrics directly from job dir
    metrics = _build_metrics(job_dir)

    # 3. Termination check
    if not metrics.get("success"):
        _dbg("not terminated normally")
        return None, "not_terminated"

    # 4. Parse engrad
    try:
        engrad_data = get_engrad(str(engrad_path))
    except Exception as exc:
        _dbg("engrad parse error: %s", exc)
        return None, "parse_failed"

    required = {"total_energy_Eh", "gradient_Eh_per_bohr", "elements", "coords_bohr"}
    missing = required - engrad_data.keys()
    if missing or not engrad_data.get("elements"):
        _dbg("incomplete engrad data (missing: %s)", missing)
        return None, "incomplete_engrad"

    natoms = len(engrad_data["elements"])
    if len(engrad_data["gradient_Eh_per_bohr"]) != 3 * natoms:
        _dbg("gradient length mismatch")
        return None, "bad_gradient"

    # 5. Parse charge and spin from inp
    inp_path = job_dir / "orca.inp"
    if not inp_path.exists():
        _dbg("no orca.inp")
        return None, "no_inp"

    try:
        charge, spin = _parse_charge_spin(inp_path)
    except Exception as exc:
        _dbg("inp parse error: %s", exc)
        return None, "inp_parse_failed"

    # 6. Extract fields from metrics
    mulliken_data = metrics.get("mulliken_population")
    scf_steps_val = metrics.get("scf_steps")
    qc_fields: dict = {}
    for key in ("integrated_densities", "s_squared_expectation", "homo_lumo_gap",
                "num_electrons_scf"):
        if key in metrics:
            qc_fields[key] = metrics[key]

    # 7. Strict validation -- skip jobs missing any required field
    if mulliken_data is None:
        _dbg("missing mulliken population data")
        return None, "missing_mulliken"
    if scf_steps_val is None:
        _dbg("missing scf_steps")
        return None, "missing_scf_steps"
    for req_field in ("integrated_densities", "s_squared_expectation", "homo_lumo_gap"):
        if req_field not in qc_fields:
            _dbg("missing %s", req_field)
            return None, f"missing_{req_field}"

    # 8. Build ASE Atoms
    atoms = _build_atoms(
        engrad_data, charge, spin, job_dir.name,
        mulliken_data=mulliken_data,
        scf_steps=scf_steps_val,
        qc_fields=qc_fields,
    )
    return atoms, None
