from __future__ import annotations

import contextlib
import gzip
import json
import os
import re
import tempfile
import time as time_mod
import warnings
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from ase.io.trajectory import TrajectoryReader
from ase.units import Bohr, Hartree
from spyrmsd.rmsd import rmsd

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import pandas as pd

from oact_utilities.utils.an66 import dict_to_numpy
from oact_utilities.utils.create import (
    elements_to_atomic_numbers,
    read_geom_from_inp_file,
    read_xyz_single_file,
)
from oact_utilities.utils.status import (
    _is_orca_atom_scf,
    check_file_termination,
    check_job_termination,
    check_sella_complete,
    pull_log_file,
)

try:
    from qtaim_gen.source.core.parse_orca import (
        find_orca_output_file,
        parse_orca_output,
        write_orca_json,
    )

    GENERATOR_AVAILABLE = True

except ImportError:
    find_orca_output_file = None  # type: ignore[assignment]
    parse_orca_output = None  # type: ignore[assignment]
    write_orca_json = None  # type: ignore[assignment]
    GENERATOR_AVAILABLE = False

# Warn only once per process when generator metrics are requested but the
# optional qtaim_generator package is missing. Bulk metrics extraction calls
# parse_generator_data once per job, so an unguarded warning would spam.
_WARNED_NO_GENERATOR = False


def _sanitize_for_json(obj: object) -> object:
    """Recursively convert numpy types and non-finite floats for JSON serialization.

    np.float64 is a subclass of Python float, so a JSONEncoder.default() override
    never sees it - the encoder handles it as a plain float first, emitting NaN/Inf
    tokens that are invalid JSON. A recursive preprocessor avoids that entirely.
    """
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (f != f or f == float("inf") or f == float("-inf")) else f
    return obj


def parse_generator_data(
    job_dir: str | Path,
    recompute: bool = False,
) -> str | None:
    """Parse ORCA .out file using qtaim_generator and return a JSON string.

    Uses generator_metrics.json in the job directory as a disk cache.
    Returns None if qtaim_generator is not installed, the output file is
    missing, or parsing fails.

    Args:
        job_dir: Path to the job directory containing the ORCA output file.
        recompute: If True, ignore the existing cache and re-parse.

    Returns:
        JSON string of parsed QTAIM data, or None.
    """
    if not GENERATOR_AVAILABLE:
        global _WARNED_NO_GENERATOR
        if not _WARNED_NO_GENERATOR:
            warnings.warn(
                "qtaim_generator (import name 'qtaim_gen') is not installed; "
                "QTAIM generator metrics will be skipped and generator_data left "
                "empty. Install it with "
                '`pip install "git+https://github.com/santi921/qtaim_generator.git"` '
                "to enable parse_generator_data.",
                stacklevel=2,
            )
            _WARNED_NO_GENERATOR = True
        return None

    job_dir = Path(job_dir)
    cache_file = job_dir / "generator_metrics.json"

    if cache_file.exists() and not recompute:
        return cache_file.read_text()

    try:
        out_path = find_orca_output_file(str(job_dir))
    except Exception:
        return None

    if out_path is None:
        return None

    try:
        result = parse_orca_output(out_path)
        json_str = json.dumps(_sanitize_for_json(result))
        cache_file.write_text(json_str)
        return json_str
    except Exception as exc:
        warnings.warn(f"generator parse failed for {job_dir}: {exc}", stacklevel=2)
        return None


def _validate_file_path(file_path: str | Path, check_exists: bool = True) -> Path:
    """Validate file path to prevent directory traversal attacks.

    Args:
        file_path: Path to validate
        check_exists: If True, raise FileNotFoundError if file doesn't exist

    Returns:
        Resolved absolute Path object

    Raises:
        ValueError: If path is invalid or attempts directory traversal
        FileNotFoundError: If check_exists=True and file doesn't exist

    Examples:
        >>> _validate_file_path("data/output.txt")  # OK if exists
        >>> _validate_file_path("../../etc/passwd")  # Raises ValueError
    """
    # Convert to Path object and resolve to absolute path
    try:
        path = Path(file_path).resolve(strict=False)
    except (OSError, RuntimeError) as e:
        raise ValueError(f"Invalid file path: {file_path}") from e

    # Check if file exists (optional)
    if check_exists:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Verify it's a file, not a directory
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

    # Check for suspicious patterns (.. in resolved path after normalization)
    # The resolve() call above should handle most traversal attempts,
    # but we add extra validation for defense in depth
    path_str = str(path)
    if ".." in path_str.split(os.sep):
        raise ValueError(f"Path contains directory traversal: {path}")

    return path


def validate_charge_spin_conservation(
    charges: list[float],
    spins: list[float],
    expected_charge: int = 0,
    expected_multiplicity: int | None = None,
    charge_tolerance: float = 0.01,
    spin_tolerance: float = 0.05,
) -> dict[str, bool | float]:
    """Validate charge and spin conservation laws.

    Args:
        charges: List of atomic charges
        spins: List of atomic spin populations
        expected_charge: Expected total molecular charge (default: 0 for neutral)
        expected_multiplicity: Expected spin multiplicity (2S+1), if known
        charge_tolerance: Tolerance for charge sum (default: ±0.01e)
        spin_tolerance: Tolerance for spin sum (default: ±0.05)

    Returns:
        Dictionary with validation results:
            - charge_sum: Sum of atomic charges
            - charge_valid: Whether charge conservation is satisfied
            - spin_sum: Sum of atomic spins
            - spin_valid: Whether spin conservation is satisfied (or True if no expected value)

    Examples:
        >>> charges = [1.65, -0.55, -0.55, -0.55]  # NpF3
        >>> spins = [4.0, 0.0, 0.0, 0.0]  # Quintet
        >>> result = validate_charge_spin_conservation(charges, spins, expected_charge=0, expected_multiplicity=5)
        >>> result['charge_valid']  # Should be True
        >>> result['spin_valid']  # Should be True
    """
    # Validate charge conservation
    charge_sum = sum(charges)
    charge_valid = abs(charge_sum - expected_charge) <= charge_tolerance

    # Issue warning if charge conservation violated
    if not charge_valid:
        warnings.warn(
            f"Charge conservation violated: sum={charge_sum:.3f}, "
            f"expected={expected_charge}, diff={abs(charge_sum - expected_charge):.3f} "
            f"(tolerance={charge_tolerance})",
            UserWarning,
            stacklevel=2,
        )

    # Validate spin if multiplicity known
    spin_sum = sum(spins)
    spin_valid = True  # Default to valid if no expected value

    if expected_multiplicity is not None:
        # Multiplicity M = 2S + 1, so S = (M - 1) / 2
        expected_total_spin = (expected_multiplicity - 1) / 2
        # Spin populations sum to 2S (since each spin is the alpha-beta difference)
        expected_spin_sum = 2 * expected_total_spin

        actual_spin = spin_sum / 2
        spin_valid = abs(actual_spin - expected_total_spin) <= spin_tolerance

        if not spin_valid:
            warnings.warn(
                f"Spin conservation violated: S={actual_spin:.3f}, "
                f"expected={expected_total_spin:.3f} (multiplicity={expected_multiplicity}), "
                f"spin_sum={spin_sum:.3f}, expected_sum={expected_spin_sum:.3f} "
                f"(tolerance={spin_tolerance})",
                UserWarning,
                stacklevel=2,
            )

    return {
        "charge_sum": charge_sum,
        "charge_valid": charge_valid,
        "spin_sum": spin_sum,
        "spin_valid": spin_valid,
    }


def validate_spin_multiplicity(
    spin: int,
    n_electrons: int | None = None,
    max_reasonable: int = 11,
) -> int:
    """Validate spin multiplicity is physically valid.

    Spin multiplicity (M = 2S+1) must be:
    - Positive integer ≥ 1
    - Consistent with electron count parity (if known)
    - Reasonable for typical chemistry (warning if > max_reasonable)

    Args:
        spin: Spin multiplicity (2S+1)
        n_electrons: Total electron count (optional, for parity check)
        max_reasonable: Maximum reasonable multiplicity (default: 11 = undectet)

    Returns:
        Validated spin multiplicity (same as input if valid)

    Raises:
        ValueError: If spin multiplicity is invalid

    Examples:
        >>> validate_spin_multiplicity(1)  # Singlet - OK
        1
        >>> validate_spin_multiplicity(3)  # Triplet - OK
        3
        >>> validate_spin_multiplicity(0)  # Invalid
        ValueError: Spin multiplicity must be ≥ 1, got 0
        >>> validate_spin_multiplicity(5, n_electrons=60)  # Check parity
        ValueError: Spin multiplicity 5 (odd) incompatible with 60 electrons (even)

    Notes:
        - M=1 (S=0): Singlet - all electrons paired
        - M=2 (S=1/2): Doublet - one unpaired electron
        - M=3 (S=1): Triplet - two unpaired electrons
        - M=4 (S=3/2): Quartet - three unpaired electrons
        - M=5 (S=2): Quintet - four unpaired electrons
        - Odd electrons → Even multiplicity (2, 4, 6, ...)
        - Even electrons → Odd multiplicity (1, 3, 5, ...)
    """
    # Must be integer
    if not isinstance(spin, int):
        raise ValueError(
            f"Spin multiplicity must be integer, got {type(spin).__name__}"
        )

    # Must be positive
    if spin < 1:
        raise ValueError(f"Spin multiplicity must be ≥ 1, got {spin}")

    # Check reasonable range (warning only)
    if spin > max_reasonable:
        warnings.warn(
            f"Spin multiplicity {spin} is very high (> {max_reasonable}). "
            "This may be an error or an unusual high-spin state.",
            UserWarning,
            stacklevel=2,
        )

    # Check electron parity if known
    if n_electrons is not None:
        # Odd electrons → even multiplicity (doublet, quartet, sextet, ...)
        # Even electrons → odd multiplicity (singlet, triplet, quintet, ...)
        expected_parity = "even" if n_electrons % 2 == 1 else "odd"
        actual_parity = "even" if spin % 2 == 0 else "odd"

        if expected_parity != actual_parity:
            raise ValueError(
                f"Spin multiplicity {spin} ({actual_parity}) incompatible with "
                f"{n_electrons} electrons (expects {expected_parity} multiplicity)"
            )

    return spin


def get_rmsd_start_final(root_dir: str) -> dict:
    """
    Calculate RMSD between initial and final geometries from a trajectory file.
    Also extract energies from the trajectory or log file.
    Args:
        root_dir (str): Directory containing the trajectory and input files.
    Returns:
        dict: {
            "rmsd": float,
            "energies_frames": List[float],
            "elements": List[str],
            "coords": np.ndarray
        }
    """
    # find xyz folder, traj file, and .inp file
    folder_results = root_dir
    files_in = os.listdir(folder_results)
    # find file with ".inp" in name
    file_density = [f for f in files_in if f.endswith(".inp")]
    # get the shortest name
    root_name = min(file_density, key=len).split(".inp")[0]

    xyz_output = os.path.join(folder_results, f"{root_name}.xyz")
    inp_file = os.path.join(folder_results, f"{root_name}.inp")
    traj_output = os.path.join(folder_results, f"{root_name}_trj.xyz")

    initial_geom = read_geom_from_inp_file(inp_file)
    # read lines from traj_output that starts with Coordinates
    # ccheck if traj_output exists

    if os.path.exists(traj_output):

        print(f"Reading trajectory from {traj_output} for RMSD calculation.")

        # Stream line-by-line to find Coordinates lines and extract energies
        lines_coords = []
        with open(traj_output) as f:
            for i, line in enumerate(f):
                if line.startswith("Coordinates"):
                    lines_coords.append(i)

        # Read again to extract energies at specific line numbers
        energies = []
        with open(traj_output) as f:
            for i, line in enumerate(f):
                if i in lines_coords:
                    energies.append(float(line.strip().split()[-1]))

    else:
        print(
            f"Trajectory file {traj_output} does not exist. Cannot compute RMSD @ ea. step."
        )

        log_file = pull_log_file(root_dir)
        energies = get_energy_from_log_file(log_file)

    if os.path.exists(xyz_output) is False:
        raise FileNotFoundError(
            f"XYZ output file {xyz_output} not found...reading positions from .inp file instead."
        )

    atoms, _ = read_xyz_single_file(xyz_output)
    elements, coords = dict_to_numpy(atoms)
    elements_ref, coords_ref = dict_to_numpy(initial_geom)  # type: ignore[arg-type]

    atomic_numbers = elements_to_atomic_numbers(elements)
    atomic_numbers_ref = elements_to_atomic_numbers(elements_ref)

    dict_return = {
        "rmsd": rmsd(coords, coords_ref, atomic_numbers, atomic_numbers_ref),
        "energies_frames": energies,
        "elements_final": elements,
        "coords_final": coords,
        "elements_init": elements_ref,
        "coords_init": coords_ref,
    }
    return dict_return


def get_rmsd_between_traj_frames(traj_file: str) -> dict:
    # traj_file = root + "opt.traj"
    traj = TrajectoryReader(traj_file)
    atoms_init_traj = traj[0]
    atoms_final_traj = traj[-1]
    # elements_init_traj = [atom.symbol for atom in atoms_init_traj]
    coords_init_traj = atoms_init_traj.get_positions()
    elements_final_traj = [atom.symbol for atom in atoms_final_traj]
    coords_final_traj = atoms_final_traj.get_positions()

    # get rmsd between first and last frame
    from spyrmsd.rmsd import rmsd

    atomic_numbers = elements_to_atomic_numbers(elements_final_traj)
    rmsd_value = rmsd(
        coords_final_traj, coords_init_traj, atomic_numbers, atomic_numbers
    )
    # print energy at each frame

    energies_frames = []
    rms_forces_frames = []
    for _, frame in enumerate(traj):
        energy = frame.get_potential_energy()
        energies_frames.append(energy)
        force = frame.get_calculator().get_forces(frame)
        # compute rms force from numpy
        mean_squared_force = np.mean(force**2)
        rms_force = float(np.sqrt(mean_squared_force))
        rms_forces_frames.append(rms_force)

    ret_dict = {
        "rmsd_value": rmsd_value,
        "elements_final": elements_final_traj,
        "coords_final": coords_final_traj,
        "energies_frames": energies_frames,
        "rms_forces_frames": rms_forces_frames,
    }
    return ret_dict


def get_geo_forces(log_file: str) -> list:
    """
    Extract geometry optimization forces from log file.
    Args:
        log_file (str): Path to the log file.
    Returns:
        List[Dict[str, float]]: List of dictionaries with RMS and Max gradients.
    """

    list_info = []

    trigger = "Geometry convergence"
    # trigger_end_a = (
    #    "-------------------------------------------------------------------------"
    # )
    # trigger_end_b = "........................................................"

    info_block_tf = False

    # Stream line-by-line instead of loading entire file (Issue #007)
    with open(log_file) as f:
        for _, line in enumerate(f):
            if trigger in line.strip():
                info_dict = {}
                info_block_tf = True

            if info_block_tf:
                if len(line.split()) > 1:
                    if (
                        line.split()[0].lower() == "rms"
                        and line.split()[1].lower() == "gradient"
                    ):
                        info_dict["RMS_Gradient"] = float(line.split()[2])
                    if (
                        line.split()[0].lower() == "max"
                        and line.split()[1].lower() == "gradient"
                    ):
                        info_dict["Max_Gradient"] = float(line.split()[2])
                        info_block_tf = False
                        list_info.append(info_dict)
                else:
                    continue

    return list_info


def parse_max_forces(output_file: str | Path) -> float | None:
    """Extract the maximum force from an ORCA output file.

    Args:
        output_file: Path to ORCA .out file.

    Returns:
        Maximum force value (in Eh/Bohr), or None if not found.

    Raises:
        ValueError: If file path is invalid or attempts directory traversal.
        FileNotFoundError: If file doesn't exist.
    """
    # Validate file path before opening (don't check existence, let try/except handle it)
    try:
        output_file = _validate_file_path(output_file, check_exists=False)
    except ValueError:
        return None  # Invalid path format

    try:
        # Stream line-by-line and keep last occurrence (Issue #007)
        # Look for "MAX gradient" in geometry optimization output
        # Example line: "MAX gradient             0.00123456"
        max_force = None
        with open(output_file) as f:
            for line in f:
                if "MAX gradient" in line:
                    parts = line.split()
                    try:
                        max_force = float(parts[-1])
                        # Keep updating - last occurrence wins
                    except (ValueError, IndexError):
                        continue

        return max_force

    except Exception:
        return None


def parse_scf_steps(output_file: str | Path) -> int | None:
    """Extract the number of SCF cycles from an ORCA output file.

    Args:
        output_file: Path to ORCA .out file.

    Returns:
        Total number of SCF iterations, or None if not found.

    Raises:
        ValueError: If file path is invalid or attempts directory traversal.
        FileNotFoundError: If file doesn't exist.
    """
    # Validate file path before opening (don't check existence, let try/except handle it)
    try:
        output_file = _validate_file_path(output_file, check_exists=False)
    except ValueError:
        return None  # Invalid path format

    try:
        # Match "SCF CONVERGED AFTER  17 CYCLES" lines from ORCA success blocks
        scf_converged_re = re.compile(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES")

        total_cycles = 0
        found = False

        with open(output_file) as f:
            for line in f:
                match = scf_converged_re.search(line)
                if match:
                    total_cycles += int(match.group(1))
                    found = True

        return total_cycles if found else None

    except Exception:
        return None


""" Format  of orca.engrad file:
# Number of atoms
#
 148
#
# The current total energy in Eh
#
  -6038.704591758878
#
# The current gradient in Eh/bohr
#
      -0.001219869801
      -0.000908215297
       0.004618780904
       0.004660568634
#
# The atomic numbers and current coordinates in Bohr
#
  95     0.0000000    0.0000000    0.0000000
   7    -7.5442081    0.6697378   -0.0184305
"""


def get_engrad(engrad_file: str) -> dict:
    """
    Extract energy and gradient information from orca.engrad file.

    Also computes the maximum force magnitude from the gradient.

    Args:
        engrad_file (str): Path to the orca.engrad file.
    Returns:
        Dict with keys: total_energy_Eh, gradient_Eh_per_bohr, elements,
        coords_bohr, max_force_Eh_per_bohr
    """

    dict_info: dict[str, Any] = {}
    # Stream line-by-line with iterator for lookahead (Issue #007)
    with open(engrad_file) as f:
        f_iter = iter(f)
        for line in f_iter:
            if "The current total energy in Eh" in line:
                # Skip one line, read energy on line i+2
                next(f_iter)  # Skip line i+1
                energy_line = next(f_iter)  # Read line i+2
                energy = float(energy_line.strip())
                dict_info["total_energy_Eh"] = energy

            if "The current gradient in Eh/bohr" in line:
                gradient = []
                next(f_iter)  # Skip line i+1
                # Read gradient values until we hit "#"
                for grad_line in f_iter:
                    if grad_line.strip() == "#":
                        break
                    gradient.append(float(grad_line.strip()))
                dict_info["gradient_Eh_per_bohr"] = gradient

            if "The atomic numbers and current coordinates in Bohr" in line:
                coords = []
                elements = []
                next(f_iter)  # Skip line i+1
                # Read coordinates until empty line
                for coord_line in f_iter:
                    if coord_line.strip() == "":
                        break
                    parts = coord_line.strip().split()
                    elements.append(int(parts[0]))
                    coords.append([float(x) for x in parts[1:4]])
                dict_info["elements"] = elements
                dict_info["coords_bohr"] = coords

    # Compute max force from gradient
    grad_values = dict_info.get("gradient_Eh_per_bohr")
    if grad_values and len(grad_values) > 0:
        try:
            gradient_arr = np.array(grad_values)
            natoms = len(gradient_arr) // 3

            if len(gradient_arr) % 3 == 0 and natoms > 0:
                gradient_3d = gradient_arr.reshape((natoms, 3))
                force_magnitudes = np.linalg.norm(gradient_3d, axis=1)
                dict_info["max_force_Eh_per_bohr"] = float(np.max(force_magnitudes))
        except Exception:
            pass

    return dict_info


def find_timings_and_cores(log_file: str) -> tuple[int | None, dict[str, float] | None]:
    """
    Extract number of processors and timing information from log file.
    Args:
        log_file (str): Path to the log file.
    Returns:
        Tuple[int, float]: Number of processors and total time in seconds.
    """
    # get dir of log_file

    termination_status = check_file_termination(log_file)

    if termination_status != 1:
        print(
            f"Job in {log_file} did not complete successfully. Cannot extract timings and cores."
        )
        return None, None

    # iterate through files_out until you hit line with "nprocs" line
    # Use deque to keep only last N lines without loading full file (Issue #007)
    nprocs: int | None = None
    with open(log_file) as f:
        # don't read whole file into memory
        for line in f:
            if "nprocs" in line:
                nprocs = int(line.strip().split()[-1])
                # break after finding first occurrence
                break

        # Keep only last 10 lines using deque (memory efficient)
        last_lines_deque = deque(f, maxlen=10)
        # Get lines [-10:-3] equivalent
        last_lines = (
            list(last_lines_deque)[:-3]
            if len(last_lines_deque) > 3
            else list(last_lines_deque)
        )

        # format is TOTAL RUN TIME: 0 days 0 hours 3 minutes 16 seconds 840 msec
        time_dict = {}
        for line in last_lines:
            if "Sum of individual times" in line:
                time_dict["Total"] = float(line.split()[5])
            if "Startup" in line:
                time_dict["Startup"] = float(line.split()[3])
            if "SCF iterations " in line:
                time_dict["SCF_iterations"] = float(line.split()[3])
            if "Property" in line:
                time_dict["Property"] = float(line.split()[3])
            if "Gradient" in line:
                time_dict["Gradient"] = float(line.split()[4])
            if "Geometry" in line:
                time_dict["Geometry"] = float(line.split()[3])

    return nprocs, time_dict


def get_full_info_all_jobs(
    root_dir: str, flux_tf: bool, check_many: bool = False, verbose: bool = False
) -> dict[str, dict[str, Any]]:
    """
    Get full performance and geometry info for all jobs in a root directory.
    Args:
        root_dir (str): Root directory containing job subdirectories.
        flux_tf (bool): Whether to look for flux- log files.
    Returns:
        Dict[str, Any]: Dictionary with performance and geometry info for each job.
    """
    perf_info: dict[str, dict[str, Any]] = {}
    # iterate through every subfolder in root_dir
    for folder in os.listdir(root_dir):

        name = folder.split("_")[0]

        folder_to_use = os.path.join(root_dir, folder)

        if os.path.isdir(folder_to_use):
            status = check_job_termination(
                folder_to_use, check_many=check_many, flux_tf=flux_tf
            )
            if verbose:
                print(f"Status for job in {folder_to_use}: {status}")

            files = os.listdir(folder_to_use)
            # print("files: ", files)
            if flux_tf:
                files_out = [
                    f for f in files if f.startswith("flux") and f.endswith("out")
                ]
            else:
                files_out = [
                    f for f in files if f.endswith("out") and not _is_orca_atom_scf(f)
                ]
                if not files_out:
                    files_out = [f for f in files if f.endswith("logs")]

            if len(files_out) > 1 and isinstance(files_out, list):
                files_out.sort(
                    key=lambda x: os.path.getmtime(os.path.join(folder_to_use, x)),
                    reverse=True,
                )

            log_file = os.path.join(folder_to_use, files_out[0])

            perf_info[name] = {"status": status}

            """
            if status != 1:
                # print(f"Job in {folder_to_use} did not complete successfully. Skipping.")
                perf_info[name] = {
                    "nprocs": None,
                    "total_time_seconds": None,
                    "geo_forces": None,
                    "rmsd_start_final": None,
                    "energies_opt": None,
                    "elements_final": None,
                    "coords_final": None,
                }
                continue
            """
            try:
                nprocs, total_time_seconds = find_timings_and_cores(log_file)
                perf_info[name]["nprocs"] = nprocs
                perf_info[name]["total_time_seconds"] = total_time_seconds

            except (FileNotFoundError, ValueError, IndexError, KeyError) as e:
                perf_info[name]["nprocs"] = None
                perf_info[name]["total_time_seconds"] = None
                print(
                    f"Could not extract timings and cores for job in {folder_to_use}: {e}"
                )

            try:
                geo_forces = get_geo_forces(log_file=log_file)
                perf_info[name]["geo_forces"] = geo_forces

            except (FileNotFoundError, ValueError, IndexError, KeyError) as e:
                perf_info[name]["geo_forces"] = None
                print(
                    f"Could not extract geometry forces for job in {folder_to_use}: {e}"
                )

            geom_info = get_rmsd_start_final(folder_to_use)
            perf_info[name]["rmsd_start_final"] = geom_info.get("rmsd", None)
            perf_info[name]["energies_opt"] = geom_info.get("energies_frames", None)
            perf_info[name]["elements_final"] = geom_info.get("elements_final", None)
            perf_info[name]["coords_final"] = geom_info.get("coords_final", None)
            perf_info[name]["elements_init"] = geom_info.get("elements_init", None)
            perf_info[name]["coords_init"] = geom_info.get("coords_init", None)

    return perf_info


def actinide_first_neighbor_distances(
    elements: list[str],
    coords: np.ndarray,
    center_symbols: list[str] | None = None,
    # neighbor_symbols: list[str] = ("O",),
    max_distance: float = 5.0,
) -> list[dict]:
    """
    Compute the distance to the first (nearest) neighbor for actinide center atoms.

    For each center element (by default the actinide series), find the nearest atom
    among `neighbor_symbols` within `max_distance` and return its distance.

    Args:
        elements: List of element symbols for the structure (e.g., ["U", "O", ...]).
        coords: Nx3 array of coordinates in Angstroms.
        center_symbols: Sequence of center element symbols to treat as centers. If
            None, defaults to the common actinide series.
        neighbor_symbols: Sequence of neighbor element symbols to consider (default: ("O",)).
        max_distance: Maximum distance (Angstrom) to search for a first neighbor.

    Returns:
        A list of dicts with keys: 'center_index', 'center_symbol', 'first_distance',
        'n_neighbors_within_cutoff', 'neighbor_index', 'neighbor_symbol'. If no
        neighbor is found within `max_distance`, 'first_distance' is np.nan and
        'n_neighbors_within_cutoff' is 0.
    """

    if center_symbols is None:
        center_symbols = [
            "Ac",
            "Th",
            "Pa",
            "U",
            "Np",
            "Pu",
            "Am",
            "Cm",
            "Bk",
            "Cf",
            "Es",
            "Fm",
            "Md",
            "No",
            "Lr",
        ]

    elements = [str(e) for e in elements]
    coords = np.asarray(coords, dtype=float)
    results: list[dict] = []

    for i, el in enumerate(elements):
        if el not in center_symbols:
            continue

        # distances to all other atoms
        dists = np.linalg.norm(coords - coords[i], axis=1)
        # exclude self
        mask = (dists > 1e-8) & (dists <= max_distance)
        neighbor_idxs = [j for j in range(len(elements)) if mask[j]]

        if len(neighbor_idxs) == 0:
            results.append(
                {
                    "center_index": i,
                    "center_symbol": el,
                    "first_distance": float("nan"),
                    "n_neighbors_within_cutoff": 0,
                    "neighbor_index": None,
                    "neighbor_symbol": None,
                }
            )
            print(
                f"No neighbors found within {max_distance} Å for center {el} at index {i}."
            )
            continue

        # find nearest neighbor
        nearest_idx = min(neighbor_idxs, key=lambda j: dists[j])
        results.append(
            {
                "center_index": i,
                "center_symbol": el,
                "first_distance": float(dists[nearest_idx]),
                "n_neighbors_within_cutoff": len(neighbor_idxs),
                "neighbor_index": int(nearest_idx),
                "neighbor_symbol": elements[nearest_idx],
            }
        )

    return results


def actinide_neighbor_mean_distances(*args, **kwargs):
    """Deprecated wrapper kept for backward compatibility.

    Use `actinide_first_neighbor_distances` which now provides first-neighbor
    distances. This wrapper will emit a DeprecationWarning.
    """
    import warnings

    warnings.warn(
        "actinide_neighbor_mean_distances is deprecated and now returns first-neighbor distances; use actinide_first_neighbor_distances instead",
        DeprecationWarning,
        stacklevel=1,
    )
    return actinide_first_neighbor_distances(*args, **kwargs)


def get_sp_info_all_jobs(root_dir: str, flux_tf: bool) -> dict[str, dict[str, Any]]:
    """
    Get full performance and geometry info for all jobs in a root directory.
    Args:
        root_dir (str): Root directory containing job subdirectories.
        flux_tf (bool): Whether to look for flux- log files.
    Returns:
        Dict[str, Any]: Dictionary with performance and geometry info for each job.
    """
    perf_info: dict[str, dict[str, Any]] = {}
    # iterate through every subfolder in root_dir
    for folder in os.listdir(root_dir):

        name = folder.split("_")[0]

        folder_to_use = os.path.join(root_dir, folder)

        if os.path.isdir(folder_to_use):
            status = check_job_termination(folder_to_use, flux_tf)

            if status != 1:
                # print(f"Job in {folder_to_use} did not complete successfully. Skipping.")
                perf_info[name] = {
                    "nprocs": None,
                    "total_time_seconds": None,
                    "energy": None,
                    "elements": None,
                    "coords_bohr": None,
                    "gradient": None,
                }
                continue

            files = os.listdir(folder_to_use)
            # print("files: ", files)
            if flux_tf:
                files_out = [
                    f for f in files if f.startswith("flux") and f.endswith("out")
                ]
            else:
                files_out = [
                    f for f in files if f.endswith("out") and not _is_orca_atom_scf(f)
                ]
                if not files_out:
                    files_out = [f for f in files if f.endswith("logs")]

            if len(files_out) > 1 and isinstance(files_out, list):
                files_out.sort(
                    key=lambda x: os.path.getmtime(os.path.join(folder_to_use, x)),
                    reverse=True,
                )

            log_file = os.path.join(folder_to_use, files_out[0])
            # just called orca.engrad
            engrad_file = os.path.join(folder_to_use, "orca.engrad")
            # print(f"Using log file: {log_file}")
            # info block
            nprocs, total_time_seconds = find_timings_and_cores(log_file)
            engrad = get_engrad(engrad_file=engrad_file)

            if nprocs is not None and total_time_seconds is not None:
                perf_info[name] = {
                    "nprocs": nprocs,
                    "total_time_seconds": total_time_seconds,
                    "energy": engrad["total_energy_Eh"],
                    "gradient": engrad["gradient_Eh_per_bohr"],
                    "elements": engrad["elements"],
                    "coords_bohr": engrad["coords_bohr"],
                }
            else:
                perf_info[name] = {
                    "nprocs": None,
                    "total_time_seconds": None,
                    "energy": engrad["total_energy_Eh"],
                    "gradient": engrad["gradient_Eh_per_bohr"],
                    "elements": engrad["elements"],
                    "coords_bohr": engrad["coords_bohr"],
                }
    return perf_info


def get_energy_from_log_file(log_file):
    """
    Extract energies from log file.
    Args:
        log_file (str): Path to the log file.
    Returns:
        List[float]: List of energies extracted from the log file.
    """
    energy_arr = []

    with open(log_file) as f:
        # don't load all into memory
        for line in f:
            if "Total Energy       :" in line:
                energy = float(line.strip().split()[3])
                energy_arr.append(energy)
    return energy_arr


def parse_final_energy(output_file: str | Path) -> float | None:
    """Extract the final energy from an ORCA output file.

    Args:
        output_file: Path to ORCA .out file.

    Returns:
        Final energy in Hartree, or None if not found.

    Raises:
        ValueError: If file path is invalid or attempts directory traversal.
        FileNotFoundError: If file doesn't exist.
    """
    # Validate file path before opening (don't check existence, let try/except handle it)
    try:
        output_file = _validate_file_path(output_file, check_exists=False)
    except ValueError:
        return None  # Invalid path format

    try:
        # Stream line-by-line and keep last occurrence (Issue #007)
        final_energy = None
        with open(output_file) as f:
            for line in f:
                if "FINAL SINGLE POINT ENERGY" in line:
                    parts = line.split()
                    try:
                        final_energy = float(parts[-1])
                        # Keep updating - last occurrence wins
                    except (ValueError, IndexError):
                        continue

        return final_energy

    except Exception:
        return None


def parse_charge_mult_from_inp(inp_file: str | Path) -> tuple[int, int] | None:
    """Extract charge and spin multiplicity from an ORCA .inp file.

    Parses the ``* xyz <charge> <mult>`` or ``*xyz <charge> <mult>`` line.

    Args:
        inp_file: Path to an ORCA ``.inp`` file (plain text, not gzipped).

    Returns:
        Tuple of (charge, multiplicity), or None if the line was not found.
    """
    try:
        inp_file = _validate_file_path(inp_file, check_exists=True)
    except (ValueError, FileNotFoundError):
        return None

    try:
        with open(inp_file) as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith("* xyz") or stripped.startswith("*xyz"):
                    parts = stripped.split()
                    # "* xyz 0 5" → ['*', 'xyz', '0', '5']
                    # "*xyz 0 5"  → ['*xyz', '0', '5']
                    if parts[0] == "*":
                        charge = int(parts[2])
                        mult = int(parts[3])
                    else:
                        charge = int(parts[1])
                        mult = int(parts[2])
                    return charge, mult
    except Exception:
        return None

    return None


def parse_mulliken_population(
    output_file: str | Path,
    expected_charge: int | None = None,
    expected_multiplicity: int | None = None,
) -> dict[str, Any] | None:
    """Extract Mulliken population analysis from an ORCA output file.

    Parses both Mulliken and Loewdin atomic charges and spin populations.

    Args:
        output_file: Path to ORCA .out file.
        expected_charge: Expected total molecular charge for validation.
            If None, charge validation is skipped.
        expected_multiplicity: Expected spin multiplicity (2S+1) for validation.
            If None, spin validation is skipped.

    Returns:
        Dictionary with keys:
            - 'mulliken_charges': List of atomic charges
            - 'mulliken_spins': List of spin populations
            - 'loewdin_charges': List of atomic charges (if available)
            - 'loewdin_spins': List of spin populations (if available)
            - 'elements': List of element symbols
            - 'indices': List of atomic indices
        Returns None if no population analysis found.

    Raises:
        ValueError: If file path is invalid or attempts directory traversal.
        FileNotFoundError: If file doesn't exist.
    """
    # Validate file path before opening (don't check existence, let try/except handle it)
    try:
        output_file = _validate_file_path(output_file, check_exists=False)
    except ValueError:
        return None  # Invalid path format

    try:
        result: dict[str, Any] = {
            "mulliken_charges": [],
            "mulliken_spins": [],
            "loewdin_charges": [],
            "loewdin_spins": [],
            "elements": [],
            "indices": [],
        }

        # Stream line-by-line instead of loading full file (Issue #007)
        with open(output_file) as f:
            # Parse both Mulliken and Loewdin sections
            for analysis_type in ["MULLIKEN", "LOEWDIN"]:
                # Reset file to beginning for each analysis type
                f.seek(0)
                header = f"{analysis_type} ATOMIC CHARGES AND SPIN POPULATIONS"

                for line in f:
                    if header in line:
                        # Skip the separator line
                        next(f, None)
                        # Parse data lines until we hit the sum line
                        temp_indices = []
                        temp_elements = []
                        temp_charges = []
                        temp_spins = []

                        for data_line in f:
                            if data_line.startswith("Sum of"):
                                break

                            line_stripped = data_line.strip()
                            if line_stripped and not line_stripped.startswith("-"):
                                parts = line_stripped.split()
                                # Handle both "Np:" and "F :" formats
                                if len(parts) >= 4:
                                    try:
                                        idx = int(parts[0])
                                        # Element can be in parts[1] (like "Np:") or parts[1]+parts[2] (like "F" ":")
                                        if parts[1].endswith(":"):
                                            element = parts[1].rstrip(":")
                                            charge = float(parts[2])
                                            spin = float(parts[3])
                                        elif len(parts) >= 5 and parts[2] == ":":
                                            element = parts[1]
                                            charge = float(parts[3])
                                            spin = float(parts[4])
                                        else:
                                            continue
                                        temp_indices.append(idx)
                                        temp_elements.append(element)
                                        temp_charges.append(charge)
                                        temp_spins.append(spin)
                                    except (ValueError, IndexError):
                                        pass

                        # Store results based on analysis type
                        if analysis_type == "MULLIKEN" and temp_charges:
                            result["mulliken_charges"] = temp_charges
                            result["mulliken_spins"] = temp_spins
                            result["elements"] = temp_elements
                            result["indices"] = temp_indices
                        elif analysis_type == "LOEWDIN" and temp_charges:
                            result["loewdin_charges"] = temp_charges
                            result["loewdin_spins"] = temp_spins
                            # Only store elements/indices if not already stored
                            if not result["elements"]:
                                result["elements"] = temp_elements
                                result["indices"] = temp_indices
                        break

        # Return None if no population analysis found
        if not result["mulliken_charges"] and not result["loewdin_charges"]:
            return None

        # Validate charge and spin conservation (optional, issues warnings if violated)
        # Use Mulliken data for validation if available, otherwise Loewdin
        charges = result.get("mulliken_charges") or result.get("loewdin_charges")
        spins = result.get("mulliken_spins") or result.get("loewdin_spins")

        if charges and spins and expected_charge is not None:
            validation = validate_charge_spin_conservation(
                charges=charges,
                spins=spins,
                expected_charge=expected_charge,
                expected_multiplicity=expected_multiplicity,
            )
            # Add validation results to output
            result["validation"] = validation

        return result

    except Exception:
        return None


# Pre-compiled regex for single-pass parser (compiled once at module level)
_SCF_CONVERGED_RE = re.compile(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES")


def parse_orca_output_single_pass(
    output_file: str | Path,
    hours_cutoff: float = 6.0,
    expected_charge: int | None = None,
    expected_multiplicity: int | None = None,
) -> dict:
    """Read an ORCA output file once and extract all metrics in a single pass.

    This replaces multiple separate file reads (parse_max_forces, parse_scf_steps,
    parse_final_energy, check_file_termination, parse_mulliken_population,
    find_timings_and_cores) with one sequential read, reducing I/O from 6x to 1x.

    Args:
        output_file: Path to ORCA .out file.
        hours_cutoff: Timeout threshold in hours for stale output files.
        expected_charge: Expected total molecular charge for population validation.
        expected_multiplicity: Expected spin multiplicity (2S+1) for validation.

    Returns:
        Dictionary with keys:
            - max_forces: Maximum force (float or None)
            - scf_steps: Total SCF iterations (int or None)
            - final_energy: Final energy in Hartree (float or None)
            - nprocs: Number of processors (int or None)
            - wall_time: Total wall time in seconds (float or None)
            - time_dict: Detailed timing breakdown (dict)
            - termination_status: 1=normal, -1=failed, -2=timeout, 0=running
            - success: True if terminated normally (bool)
            - is_timeout: True if timed out (bool)
            - mulliken_population: Population analysis dict or None
            - num_electrons_scf: Exact electron count from the NEL line
              (int or None)
    """
    output_file = Path(output_file)

    # Accumulators
    max_forces: float | None = None
    scf_total = 0
    scf_found = False
    final_energy: float | None = None
    nprocs: int | None = None
    num_electrons_scf: int | None = None
    last_lines: deque[str] = deque(maxlen=30)

    # Population parsing state machine
    # States: None, "skip_separator", "reading_data"
    pop_state: str | None = None
    pop_target: str | None = None  # "mulliken" or "loewdin"
    mulliken_data: dict[str, list] = {
        "charges": [],
        "spins": [],
        "elements": [],
        "indices": [],
    }
    loewdin_data: dict[str, list] = {
        "charges": [],
        "spins": [],
        "elements": [],
        "indices": [],
    }

    try:
        with open(output_file, errors="replace") as f:
            for line in f:
                last_lines.append(line)

                # -- Population state machine (checked first for throughput) --
                if pop_state == "skip_separator":
                    pop_state = "reading_data"
                    continue
                elif pop_state == "reading_data":
                    stripped = line.strip()
                    if stripped.startswith("Sum of"):
                        pop_state = None
                    elif stripped and not stripped.startswith("-"):
                        target = (
                            mulliken_data if pop_target == "mulliken" else loewdin_data
                        )
                        parts = stripped.split()
                        if len(parts) >= 4:
                            try:
                                idx = int(parts[0])
                                if parts[1].endswith(":"):
                                    element = parts[1].rstrip(":")
                                    charge = float(parts[2])
                                    spin = float(parts[3])
                                elif len(parts) >= 5 and parts[2] == ":":
                                    element = parts[1]
                                    charge = float(parts[3])
                                    spin = float(parts[4])
                                else:
                                    continue
                                target["indices"].append(idx)
                                target["elements"].append(element)
                                target["charges"].append(charge)
                                target["spins"].append(spin)
                            except (ValueError, IndexError):
                                pass
                    continue

                # -- Population section headers --
                if "MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS" in line:
                    pop_state = "skip_separator"
                    pop_target = "mulliken"
                    mulliken_data = {
                        "charges": [],
                        "spins": [],
                        "elements": [],
                        "indices": [],
                    }
                    continue
                elif "LOEWDIN ATOMIC CHARGES AND SPIN POPULATIONS" in line:
                    pop_state = "skip_separator"
                    pop_target = "loewdin"
                    loewdin_data = {
                        "charges": [],
                        "spins": [],
                        "elements": [],
                        "indices": [],
                    }
                    continue

                # -- Simple metrics (string containment checks) --
                if "MAX gradient" in line:
                    parts = line.split()
                    try:
                        max_forces = float(parts[-1])
                    except (ValueError, IndexError):
                        pass

                elif "FINAL SINGLE POINT ENERGY" in line:
                    parts = line.split()
                    try:
                        final_energy = float(parts[-1])
                    except (ValueError, IndexError):
                        pass

                elif nprocs is None and "nprocs" in line:
                    try:
                        nprocs = int(line.strip().split()[-1])
                    except (ValueError, IndexError):
                        pass

                # Exact SCF electron count. Cannot be derived from the geometry
                # because ECPs replace core electrons (NpF3: sum(Z)=120, NEL=60).
                elif (
                    num_electrons_scf is None
                    and "Number of Electrons" in line
                    and "NEL" in line
                ):
                    try:
                        num_electrons_scf = int(line.strip().split()[-1])
                    except (ValueError, IndexError):
                        pass

                else:
                    match = _SCF_CONVERGED_RE.search(line)
                    if match:
                        scf_total += int(match.group(1))
                        scf_found = True

    except (OSError, UnicodeDecodeError, EOFError):
        # Corrupted or inaccessible file
        return {
            "max_forces": None,
            "scf_steps": None,
            "final_energy": None,
            "nprocs": None,
            "wall_time": None,
            "time_dict": {},
            "termination_status": 0,
            "success": False,
            "is_timeout": False,
            "mulliken_population": None,
            "num_electrons_scf": None,
        }

    # -- Termination status from last 10 lines --
    if any("ORCA TERMINATED NORMALLY" in ln for ln in last_lines):
        termination_status = 1
    elif any(("aborting the run" in ln or "Error" in ln) for ln in last_lines):
        termination_status = -1
    else:
        # No definitive signal -- check file age for timeout
        try:
            if os.path.getmtime(output_file) < (time_mod.time() - hours_cutoff * 3600):
                termination_status = -2
            else:
                termination_status = 0
        except OSError:
            termination_status = 0

    # -- Timing extraction from last lines --
    time_dict: dict[str, float] = {}
    if termination_status == 1:
        for ln in last_lines:
            try:
                if "Sum of individual times" in ln:
                    time_dict["Total"] = float(ln.split()[5])
                elif "Startup" in ln:
                    time_dict["Startup"] = float(ln.split()[3])
                elif "SCF iterations " in ln:
                    time_dict["SCF_iterations"] = float(ln.split()[3])
                elif "Property" in ln:
                    time_dict["Property"] = float(ln.split()[3])
                elif "Gradient" in ln:
                    time_dict["Gradient"] = float(ln.split()[4])
                elif "Geometry" in ln:
                    time_dict["Geometry"] = float(ln.split()[3])
            except (ValueError, IndexError):
                pass

    # -- Build population result --
    mulliken_pop = _build_population_result(
        mulliken_data,
        loewdin_data,
        expected_charge,
        expected_multiplicity,
    )

    return {
        "max_forces": max_forces,
        "scf_steps": scf_total if scf_found else None,
        "final_energy": final_energy,
        "nprocs": nprocs,
        "wall_time": time_dict.get("Total"),
        "time_dict": time_dict,
        "termination_status": termination_status,
        "success": termination_status == 1,
        "is_timeout": termination_status == -2,
        "mulliken_population": mulliken_pop,
        "num_electrons_scf": num_electrons_scf,
    }


def _build_population_result(
    mulliken_data: dict[str, list],
    loewdin_data: dict[str, list],
    expected_charge: int | None,
    expected_multiplicity: int | None,
) -> dict[str, Any] | None:
    """Build population analysis result dict from parsed data.

    Args:
        mulliken_data: Parsed Mulliken charges/spins/elements/indices.
        loewdin_data: Parsed Loewdin charges/spins/elements/indices.
        expected_charge: Expected total charge for validation.
        expected_multiplicity: Expected multiplicity for validation.

    Returns:
        Population analysis dict or None if no data found.
    """
    result: dict[str, Any] = {
        "mulliken_charges": mulliken_data["charges"],
        "mulliken_spins": mulliken_data["spins"],
        "loewdin_charges": loewdin_data["charges"],
        "loewdin_spins": loewdin_data["spins"],
        "elements": mulliken_data["elements"] or loewdin_data["elements"],
        "indices": mulliken_data["indices"] or loewdin_data["indices"],
    }

    if not result["mulliken_charges"] and not result["loewdin_charges"]:
        return None

    # Validate charge and spin conservation
    charges = result.get("mulliken_charges") or result.get("loewdin_charges")
    spins = result.get("mulliken_spins") or result.get("loewdin_spins")

    if charges and spins and expected_charge is not None:
        validation = validate_charge_spin_conservation(
            charges=charges,
            spins=spins,
            expected_charge=expected_charge,
            expected_multiplicity=expected_multiplicity,
        )
        result["validation"] = validation

    return result


# Bumped whenever the cached metrics dict gains or changes keys. A cache
# written under a different version is rejected and re-parsed, otherwise warm
# caches would keep serving results that silently lack the new keys.
_ORCA_CACHE_SCHEMA_VERSION = 2


def write_orca_cache(cache_path: Path, metrics: dict, source_mtime: float) -> None:
    """Write metrics dict as JSON cache file with atomic rename.

    Silent on failure -- a failed cache write never blocks metrics extraction.

    Args:
        cache_path: Path to write the cache file.
        metrics: Metrics dictionary from parse_job_metrics.
        source_mtime: mtime of the source ORCA output file for staleness detection.
    """
    data = {
        **metrics,
        "_source_mtime": source_mtime,
        "_schema_version": _ORCA_CACHE_SCHEMA_VERSION,
    }
    tmp = cache_path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(data))
        os.replace(str(tmp), str(cache_path))
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()


def read_orca_cache(cache_path: Path, source_mtime: float) -> dict[str, Any] | None:
    """Read cached metrics from JSON file.

    Returns None if the cache is missing, stale, corrupt, or written under a
    different schema version, triggering fallback to a full ORCA output parse.

    Args:
        cache_path: Path to the cache file.
        source_mtime: mtime of the source ORCA output file.

    Returns:
        Metrics dict if cache is valid, None otherwise.
    """
    try:
        if not cache_path.exists():
            return None
        data: dict[str, Any] = json.loads(cache_path.read_text())
        if data.get("_source_mtime", 0) < source_mtime:
            return None
        if data.get("_schema_version") != _ORCA_CACHE_SCHEMA_VERSION:
            return None
        data.pop("_source_mtime", None)
        data.pop("_schema_version", None)
        return data
    except (json.JSONDecodeError, OSError, KeyError):
        return None


def _engrad_force_max(job_dir: Path, unzip: bool) -> float | None:
    """Largest per-atom gradient norm (Eh/Bohr) from a job's .engrad file.

    Returns None when the directory holds no .engrad or the file is unreadable:
    a truncated engrad from a killed job must never discard an otherwise good
    output parse.

    Args:
        job_dir: The job directory.
        unzip: Look for ``*.engrad.gz`` (quacc) instead of a plain file.

    Returns:
        The force norm, or None.
    """
    try:
        if unzip:
            matches = list(job_dir.glob("*.engrad.gz"))
            if not matches:
                return None
            with gzip.open(matches[0], "rt", errors="replace") as f_in:
                with tempfile.NamedTemporaryFile(
                    mode="w", delete=False, suffix=".engrad"
                ) as f_out:
                    f_out.write(f_in.read())
                    temp_path = f_out.name
            try:
                return get_engrad(temp_path).get("max_force_Eh_per_bohr")
            finally:
                os.unlink(temp_path)

        engrad_file = job_dir / "orca.engrad"
        if not engrad_file.exists():
            # Direct ORCA runs name the engrad after the input basename.
            candidates = sorted(job_dir.glob("*.engrad"))
            if not candidates:
                return None
            engrad_file = candidates[0]
        return get_engrad(str(engrad_file)).get("max_force_Eh_per_bohr")
    except Exception:
        return None


def parse_job_metrics(
    job_dir: str | Path,
    unzip: bool = False,
    hours_cutoff: float = 6.0,
    recompute: bool = False,
    with_engrad: bool = True,
) -> dict[str, float | int | None]:
    """Extract multiple metrics from ORCA output files in a job directory.

    This function handles both regular and gzipped ORCA output files.
    max_forces comes from the output's MAX gradient line when present and falls
    back to the .engrad file; force_max always comes from .engrad when it exists.
    The two are different quantities -- see Returns.

    Uses check_file_termination() to robustly detect job completion status,
    including timeouts, errors, and aborted runs.

    When a cache file (orca_metrics.json) exists and is fresh, returns cached
    metrics without re-reading the ORCA output. After a full parse, writes a
    cache file for subsequent calls.

    Args:
        job_dir: Path to job directory containing ORCA output.
        unzip: If True, look for gzipped files (e.g., quacc output).
        hours_cutoff: Timeout threshold in hours for stale output files (default: 6.0).
        recompute: If True, skip cache read and regenerate the cache file.
        with_engrad: If True, read the .engrad file for force_max (and for
            max_forces when the output printed no MAX gradient). Pass False from
            a caller that parses the .engrad itself -- census does -- to avoid
            opening the same file twice per job, which is the dominant cost on a
            latency-bound filesystem.

    Returns:
        Dictionary with keys:
            - max_forces: Optimization-level max force (float or None). ORCA's
                MAX gradient *component*, or the .engrad norm when the output
                printed none, or Sella's final fmax on a Sella job. Mixed
                provenance -- use force_max to threshold on a single quantity.
            - force_max: Largest per-atom gradient *norm* from .engrad in
                Eh/Bohr (float or None). None when no .engrad is present.
            - scf_steps: Number of SCF iterations (int or None)
            - final_energy: Final energy in Hartree (float or None)
            - success: True if job completed successfully (bool)
            - is_timeout: True if job timed out (bool)
            - termination_status: Raw status from check_file_termination (int)
                1 = normal termination, -1 = failed/aborted, -2 = timeout, 0 = running
            - mulliken_population: Dict with charges/spins if available (dict or None)
            - num_electrons_scf: Exact SCF electron count, ECP-aware (int or None)
    """
    job_dir = Path(job_dir)
    cache_path = job_dir / "orca_metrics.json"

    _empty_result: dict = {
        "max_forces": None,
        "force_max": None,
        "scf_steps": None,
        "final_energy": None,
        "success": False,
        "is_timeout": False,
        "termination_status": 0,
        "mulliken_population": None,
        "num_electrons_scf": None,
    }

    # Try cache before doing any I/O on the full ORCA output
    if not recompute:
        try:
            # Find source file for mtime comparison
            if unzip:
                gz_files = list(job_dir.glob("*.out.gz"))
                source_file = gz_files[0] if gz_files else None
            else:
                source_file_str = pull_log_file(str(job_dir))
                source_file = Path(source_file_str) if source_file_str else None

            if source_file is not None and source_file.exists():
                source_mtime = os.path.getmtime(str(source_file))
                cached = read_orca_cache(cache_path, source_mtime)
                # Sella caches without this key hold max_forces in eV/Angstrom.
                if (
                    cached is not None
                    and cached.get("sella_steps") is not None
                    and "sella_fmax_ev_ang" not in cached
                ):
                    cached = None
                if cached is not None:
                    # A cache written by a with_engrad=False caller (census,
                    # which parses the .engrad itself) has no force_max. Fill
                    # it in rather than serving the gap on, and write it back so
                    # the corpus converges on complete caches.
                    if with_engrad and cached.get("force_max") is None:
                        filled = _engrad_force_max(job_dir, unzip)
                        if filled is not None:
                            cached["force_max"] = filled
                            if cached.get("max_forces") is None:
                                cached["max_forces"] = filled
                            write_orca_cache(cache_path, cached, source_mtime)
                    cached["_cache_hit"] = True
                    return cached
        except OSError:
            pass  # Fall through to full parse

    try:
        # Parse charge/multiplicity from .inp file for population validation
        expected_charge = None
        expected_multiplicity = None
        force_max: float | None = None

        if unzip:
            # Look for gzipped output
            gz_files = list(job_dir.glob("*.out.gz"))
            if not gz_files:
                return dict(_empty_result)

            # Unzip to temp file (use errors='replace' to handle corrupted files)
            with gzip.open(gz_files[0], "rt", errors="replace") as f_in:
                content = f_in.read()
                with tempfile.NamedTemporaryFile(
                    mode="w", delete=False, suffix=".out"
                ) as f_out:
                    f_out.write(content)
                    temp_path = f_out.name

            try:
                # Parse charge/mult from gzipped .inp
                inp_gz = list(job_dir.glob("*.inp.gz"))
                if inp_gz:
                    with gzip.open(inp_gz[0], "rt", errors="replace") as f_in:
                        with tempfile.NamedTemporaryFile(
                            mode="w", delete=False, suffix=".inp"
                        ) as f_out:
                            f_out.write(f_in.read())
                            inp_temp = f_out.name
                    try:
                        charge_mult = parse_charge_mult_from_inp(inp_temp)
                        if charge_mult is not None:
                            expected_charge, expected_multiplicity = charge_mult
                    finally:
                        os.unlink(inp_temp)

                # Single-pass parse of the unzipped temp file
                result = parse_orca_output_single_pass(
                    temp_path,
                    hours_cutoff=hours_cutoff,
                    expected_charge=expected_charge,
                    expected_multiplicity=expected_multiplicity,
                )

                # engrad gives the per-atom gradient norm (force_max), and a
                # more reliable max_forces when the output printed no MAX
                # gradient.
                if with_engrad:
                    force_max = _engrad_force_max(job_dir, unzip=True)
                    if result["max_forces"] is None:
                        result["max_forces"] = force_max
            finally:
                os.unlink(temp_path)
        else:
            # Regular (non-gzipped) output file
            output_file = pull_log_file(str(job_dir))

            # Parse charge/mult from .inp
            inp_files = list(job_dir.glob("*.inp"))
            if inp_files:
                charge_mult = parse_charge_mult_from_inp(inp_files[0])
                if charge_mult is not None:
                    expected_charge, expected_multiplicity = charge_mult

            # Single-pass parse -- reads file once instead of 6 separate reads
            result = parse_orca_output_single_pass(
                output_file,
                hours_cutoff=hours_cutoff,
                expected_charge=expected_charge,
                expected_multiplicity=expected_multiplicity,
            )

            # engrad gives the per-atom gradient norm (force_max), and a more
            # reliable max_forces when the output printed no MAX gradient.
            if with_engrad:
                force_max = _engrad_force_max(job_dir, unzip=False)
                if result["max_forces"] is None:
                    result["max_forces"] = force_max

        # Check for Sella optimization results and merge metrics.
        # Use run_sella.py as canonical Sella detection marker (matches
        # check_job_termination in status.py), then read sella_status.txt
        # for actual convergence data.
        sella_status_file = job_dir / "sella_status.txt"

        if (job_dir / "run_sella.py").exists() and sella_status_file.exists():
            sella_status = _parse_sella_status(sella_status_file)
            sella_converged = sella_status.get("status") == "CONVERGED"

            # Override success/termination based on Sella convergence
            result["success"] = sella_converged
            result["termination_status"] = 1 if sella_converged else -1

            # Use Sella's final fmax as the optimization-level max_forces. ASE
            # reports it in eV/Angstrom; max_forces is Eh/Bohr everywhere else.
            fmax_ev_ang = sella_status.get("final_fmax")
            if fmax_ev_ang is not None:
                result["sella_fmax_ev_ang"] = fmax_ev_ang
                result["max_forces"] = float(fmax_ev_ang) / (Hartree / Bohr)

            # Pull total steps from sella_status.txt (avoids extra file read)
            if sella_status.get("steps") is not None:
                result["sella_steps"] = sella_status["steps"]

            # Note: scf_steps and wall_time from orca.out reflect only the
            # last Sella ORCA call, not the full optimization.

        # Build final metrics dict
        final_result = {
            "max_forces": result["max_forces"],
            "force_max": force_max,
            "scf_steps": result["scf_steps"],
            "final_energy": result["final_energy"],
            "success": result["success"],
            "is_timeout": result["is_timeout"],
            "termination_status": result["termination_status"],
            "mulliken_population": result["mulliken_population"],
            "num_electrons_scf": result.get("num_electrons_scf"),
            # Pass through extra fields for dashboard use
            "nprocs": result.get("nprocs"),
            "wall_time": result.get("wall_time"),
            "time_dict": result.get("time_dict"),
            "sella_steps": result.get("sella_steps"),
            "sella_fmax_ev_ang": result.get("sella_fmax_ev_ang"),
        }

        # Write cache for subsequent calls (silent on failure)
        try:
            if unzip:
                gz_files = list(job_dir.glob("*.out.gz"))
                src = gz_files[0] if gz_files else None
            else:
                src_str = pull_log_file(str(job_dir))
                src = Path(src_str) if src_str else None

            if src is not None and src.exists():
                write_orca_cache(cache_path, final_result, os.path.getmtime(str(src)))
        except OSError:
            pass

        return final_result

    except Exception as e:
        result = dict(_empty_result)
        result["error"] = str(e)
        return result


def _parse_sella_status(status_file: Path) -> dict[str, str | float | int]:
    """Parse sella_status.txt written by run_sella_optimization.

    Args:
        status_file: Path to sella_status.txt.

    Returns:
        Dictionary with keys: status (str), steps (int), final_fmax (float).
    """
    result: dict[str, str | float | int] = {}
    with open(status_file) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key == "status":
                result["status"] = value
            elif key == "steps":
                result["steps"] = int(value)
            elif key == "final_fmax":
                result["final_fmax"] = float(value)
            elif key == "message":
                result["message"] = value
    return result


def parse_sella_log(sella_log_file: str, filter: bool = False) -> dict:
    """
    Parse a Sella optimization log file for steps, forces, and energies.

    Args:
        sella_log_file (str): Path to the Sella log file.
    Returns:
        dict: Parsed data with keys 'steps', 'forces', 'energy_frames',
              or empty dict if file doesn't exist or has no data.

    """

    # check if sella.log exists in root_dir

    if not os.path.exists(sella_log_file):
        return {}

    # Stream line-by-line instead of loading full file (Issue #007)
    forces = []
    steps = []
    energy = []

    with open(sella_log_file) as f:
        for line in f:
            if "Sella" in line:
                steps.append(int(line.split()[1]))
                forces.append(float(line.split()[4]))
                energy.append(float(line.split()[3]))

    if len(forces) == 0:
        return {}

    dict_ret = {"steps": steps, "forces": forces, "energy_frames": energy}

    return dict_ret


def get_full_info_all_jobs_sella(
    root_dir: str, verbose: bool = False, fmax: float = 0.05
) -> dict[str, dict[str, Any]]:
    """
    Get full performance and geometry info for all jobs in a root directory.
    Args:
        root_dir (str): Root directory containing job subdirectories.
        flux_tf (bool): Whether to look for flux- log files.
    Returns:
        Dict[str, Any]: Dictionary with performance and geometry info for each job.
    """

    perf_info: dict[str, dict[str, Any]] = {}
    # iterate through every subfolder in root_dir
    for folder in os.listdir(root_dir):

        name = folder.split("_")[0]

        folder_to_use = os.path.join(root_dir, folder)

        if os.path.isdir(folder_to_use):

            sella_log_tf = check_sella_complete(folder_to_use, fmax=fmax)
            dft_log_tf = check_job_termination(
                folder_to_use, check_many=False, flux_tf=False
            )

            if verbose:
                print(
                    f"Status for job in {folder_to_use}: DFT: {dft_log_tf}, Sella: {sella_log_tf}"
                )

            status = 1 if (sella_log_tf) else 0
            if dft_log_tf == -1:
                status = -1

            # check if the files "opt.traj", "sella.log", "orca.engrad" exist
            # files = os.listdir(folder_to_use)
            traj_file = os.path.join(folder_to_use, "opt.traj")
            sella_log = os.path.join(folder_to_use, "sella.log")
            engrad_file = os.path.join(folder_to_use, "orca.engrad")

            perf_info[name] = {"status": status}
            print(f"Processing job {name} in {folder_to_use} with status {status}.")

            try:
                rmsd_traj = get_rmsd_between_traj_frames(traj_file)
                perf_info[name] = {"status": status}
                perf_info[name]["rmsd_start_final"] = rmsd_traj["rmsd_value"]
                perf_info[name]["elements_final"] = rmsd_traj["elements_final"]
                perf_info[name]["coords_final"] = rmsd_traj["coords_final"]
                perf_info[name]["energies_opt"] = rmsd_traj["energies_frames"]
                perf_info[name]["rms_forces_frames"] = rmsd_traj["rms_forces_frames"]
            except (FileNotFoundError, ValueError, IndexError, KeyError, OSError) as e:
                perf_info[name]["rmsd_start_final"] = None
                perf_info[name]["elements_final"] = None
                perf_info[name]["coords_final"] = None
                perf_info[name]["energies_opt"] = None
                perf_info[name]["rms_forces_frames"] = None
                if verbose:
                    print(
                        f"Could not extract RMSD from traj for job in {folder_to_use}: {e}"
                    )

            try:
                dict_sella = parse_sella_log(sella_log)
                perf_info[name]["sella_steps"] = dict_sella.get("steps", [])
                perf_info[name]["sella_forces"] = dict_sella.get("forces", [])
                perf_info[name]["sella_energy_frames"] = dict_sella.get(
                    "energy_frames", []
                )
            except (FileNotFoundError, ValueError, IndexError, KeyError) as e:
                perf_info[name]["sella_steps"] = None
                perf_info[name]["sella_forces"] = None
                perf_info[name]["sella_energy_frames"] = None
                if verbose:
                    print(
                        f"Could not extract Sella log info for job in {folder_to_use}: {e}"
                    )

            try:
                dict_engrad = get_engrad(engrad_file)
                perf_info[name]["energy_final_Eh"] = dict_engrad.get(
                    "total_energy_Eh", None
                )
                perf_info[name]["gradient_final_Eh_per_bohr"] = dict_engrad.get(
                    "gradient_Eh_per_bohr", None
                )
                perf_info[name]["elements_engrad"] = dict_engrad.get("elements", None)
                perf_info[name]["coords_final_bohr"] = dict_engrad.get(
                    "coords_bohr", None
                )
            except (FileNotFoundError, ValueError, IndexError, KeyError) as e:
                perf_info[name]["energy_final_Eh"] = None
                perf_info[name]["gradient_final_Eh_per_bohr"] = None
                perf_info[name]["elements_engrad"] = None
                perf_info[name]["coords_final_bohr"] = None
                if verbose:
                    print(
                        f"Could not extract orca.engrad info for job in {folder_to_use}: {e}"
                    )
    return perf_info


def plot_element_vs_lot(
    df: pd.DataFrame,
    element_col: str = "element",
    lot_col: str = "lot",
    value_col: str = "distance",
    element_order: list[str] | None = None,
    lot_styles: dict[str, dict] | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Plot a value (e.g., bond distance) vs element, comparing levels of theory.

    Creates a scatter plot with elements on the x-axis and values on the y-axis,
    using different markers/colors for each level of theory (LOT).

    Args:
        df: DataFrame containing the data to plot.
        element_col: Column name for element symbols.
        lot_col: Column name for level of theory.
        value_col: Column name for the numeric value to plot.
        element_order: Optional list specifying element order on x-axis.
            If None, defaults to actinide series order.
        lot_styles: Optional dict mapping LOT names to style dicts with keys:
            'marker', 'color', 'label', 'facecolor', 'edgecolor'.
            If None, uses default styles for 'x2c' and 'omol'.
        ylabel: Y-axis label. If None, uses value_col.
        title: Plot title. If None, auto-generates from value_col.
        ax: Optional matplotlib Axes to plot on. If None, creates new figure.

    Returns:
        The matplotlib Axes object with the plot.

    Example:
        >>> ax = plot_element_vs_lot(
        ...     df_neighbors,
        ...     element_col='element',
        ...     lot_col='lot',
        ...     value_col='distance'
        ... )
        >>> plt.show()
    """
    import matplotlib.pyplot as plt

    # Default actinide order
    if element_order is None:
        element_order = [
            "Ac",
            "Th",
            "Pa",
            "U",
            "Np",
            "Pu",
            "Am",
            "Cm",
            "Bk",
            "Cf",
            "Es",
            "Fm",
            "Md",
            "No",
            "Lr",
        ]

    # Default LOT styles
    if lot_styles is None:
        lot_styles = {
            "x2c": {
                "marker": "s",
                "color": "#E57373",
                "label": "x2c",
                "facecolor": "#E57373",
            },
            "omol": {
                "marker": "^",
                "color": "#64B5F6",
                "label": "omol",
                "facecolor": "#64B5F6",
            },
        }

    # Filter to valid data
    df_plot = df[
        (df[element_col] != "")
        & (df[value_col].notna())
        & (df[element_col].isin(element_order))
    ].copy()

    if df_plot.empty:
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No valid data to plot", ha="center", va="center")
        return ax

    # Create element order mapping
    element_order_map = {el: i for i, el in enumerate(element_order)}
    df_plot["element_order"] = df_plot[element_col].map(element_order_map)

    # Create axes if not provided
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    # Plot each LOT
    lots_in_data = df_plot[lot_col].unique()
    n_lots = len(lots_in_data)

    for i, lot in enumerate(sorted(lots_in_data)):
        lot_data = df_plot[df_plot[lot_col] == lot].sort_values("element_order")
        style = lot_styles.get(
            lot,
            {
                "marker": "o",
                "color": f"C{i}",
                "label": lot,
                "facecolor": f"C{i}",
            },
        )

        # Add jitter to avoid overlapping points
        jitter = (i - (n_lots - 1) / 2) * 0.15
        x_positions = lot_data["element_order"] + jitter

        # Handle hollow markers (facecolor='white' or 'none')
        facecolor = style.get("facecolor", style["color"])
        if facecolor in ("white", "none"):
            ax.scatter(
                x_positions,
                lot_data[value_col],
                marker=style["marker"],
                s=80,
                facecolors="white",
                edgecolors=style.get("edgecolor", style["color"]),
                linewidths=1.5,
                label=style.get("label", lot),
                alpha=0.8,
            )
        else:
            ax.scatter(
                x_positions,
                lot_data[value_col],
                marker=style["marker"],
                s=80,
                c=facecolor,
                label=style.get("label", lot),
                alpha=0.8,
            )

    # Set x-axis ticks to element symbols
    elements_present = sorted(
        df_plot[element_col].unique(), key=lambda x: element_order_map.get(x, 99)
    )
    tick_positions = [element_order_map[el] for el in elements_present]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(elements_present, fontsize=11)

    # Labels and styling
    ax.set_xlabel("Element", fontsize=12)
    ax.set_ylabel(ylabel if ylabel else value_col, fontsize=12)
    ax.set_title(
        title if title else f"{value_col.replace('_', ' ').title()} by Element and LOT",
        fontsize=13,
    )
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")

    return ax
