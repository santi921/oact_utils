# modified from om-data: https://github.com/Open-Catalyst-Project/om-data

import math
import os
import re
from shutil import which

from ase import Atoms
from ase.calculators.orca import ORCA, OrcaProfile
from ase.optimize import LBFGS
from sella import Sella

from oact_utilities.utils.basis import (
    BASIS_DICT,  # noqa: F401  (re-export)
    count_basis_functions,
)
from oact_utilities.utils.create import read_xyz_from_orca

# BASIS_DICT is imported for backwards compatibility with callers that do
# `from ...calc import BASIS_DICT`; it now lives in oact_utilities.utils.basis
# so workflow DB creation can count basis functions without importing this
# module (which pulls in sella and ase.calculators.orca).

# ECP sizes taken from Table 6.5 in the Orca 5.0.3 manual
# Covers def2 basis (Z=37-86) and heavier elements (Z=87-102)
ECP_SIZE = {
    **{i: 28 for i in range(37, 55)},
    **{i: 46 for i in range(55, 58)},
    **{i: 28 for i in range(58, 72)},
    **{i: 60 for i in range(72, 89)},
    **{i: 78 for i in range(89, 103)},
}


ACTINIDE_LIST = [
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

# ORCA_FUNCTIONAL = ""
ORCA_BASIS = "def2-TZVPD"
ORCA_SIMPLE_INPUT = [
    "RIJCOSX",
    "def2/J",
    "NoUseSym",
    "DIIS",
    "NOSOSCF",
    "NormalConv",
    "DEFGRID3",
    "ALLPOP",
    "NoTRAH",  # SV - add for TM complexes
]

ORCA_SIMPLE_INPUT_X2C = [
    "DLU-X2C",
    "RIJCOSX",
    "AutoAux",
    "NoUseSym",
    "DIIS",
    "NOSOSCF",
    "NormalConv",
    "DEFGRID3",
    "ALLPOP",
    "NoTRAH",  # SV - add for TM complexes
]

ORCA_SIMPLE_INPUT_DK3 = [
    "DKH",
    "RIJCOSX",
    "SARC/J",
    "NoUseSym",
    "DIIS",
    "NOSOSCF",
    "NormalConv",
    "DEFGRID3",
    "ALLPOP",
    "NoTRAH",  # SV - add for TM complexes
]

ORCA_BLOCKS = [
    "%scf \n  Convergence Tight\n  maxiter 500\n  THRESH 1e-12\n  TCUT 1e-13\n  Shift Shift 0.1 ErrOff 0.1 end\n  DIISMaxEq   7\n  Guess PModel\nend",
    "%elprop Dipole true Quadrupole true end",
    "%output Print[P_ReducedOrbPopMO_L] 1 Print[P_ReducedOrbPopMO_M] 1 Print[P_BondOrder_L] 1 Print[P_BondOrder_M] 1 Print[P_Fockian] 1 Print[P_OrbEn] 2 Print[ P_Hirshfeld ] 1 end",
]

ORCA_BLOCKS_BASE = [
    "%scf \n  Convergence Tight\n  maxiter 600\n  THRESH 1e-12\n  TCUT 1e-13\nend",
    "%elprop Dipole true Quadrupole true end",
    "%output Print[P_ReducedOrbPopMO_L] 1 Print[P_ReducedOrbPopMO_M] 1 Print[P_BondOrder_L] 1 Print[P_BondOrder_M] 1 Print[P_Fockian] 1 Print[P_OrbEn] 2 Print[ P_Hirshfeld ] 1 end",
]

ORCA_BLOCKS_X2C = [
    "%rel \n  FiniteNuc     true\n  DLU         true\n  LightAtomThresh 0\nend",
    "%scf \n  Convergence Tight\n  maxiter 500\n  THRESH 1e-12\n  TCUT 1e-13\n  Shift Shift 0.1 ErrOff 0.1 end\nend",
    "%elprop Dipole true Quadrupole true end",
    "%output Print[P_ReducedOrbPopMO_L] 1 Print[P_ReducedOrbPopMO_M] 1 Print[P_BondOrder_L] 1 Print[P_BondOrder_M] 1 Print[P_Fockian] 1 Print[P_OrbEn] 2 Print[ P_Hirshfeld ] 1 end",
]

ORCA_BLOCKS_DK3 = [
    "%rel \n  FiniteNuc     true\nend\n",
    "%scf \n  Convergence Tight\n  maxiter 500\n  THRESH 1e-12\n  TCUT 1e-13\n  Shift Shift 0.1 ErrOff 0.1 end\nend",
    "%elprop Dipole true Quadrupole true end",
    "%output Print[P_ReducedOrbPopMO_L] 1 Print[P_ReducedOrbPopMO_M] 1 Print[P_BondOrder_L] 1 Print[P_BondOrder_M] 1 Print[P_Fockian] 1 Print[P_OrbEn] 2 Print[ P_Hirshfeld ] 1 end",
]

# PM3 semiempirical -- for fast debug runs only, no Gaussian basis.
# No %scf, %elprop, or %output blocks are needed or valid for NDDO methods.
ORCA_SIMPLE_INPUT_PM3: list[str] = ["NoUseSym"]

NBO_FLAGS = '%nbo NBOKEYLIST = "$NBO NPA NBO E2PERT 0.1 $END" end'  # SV - turn off??

# Mapping from user-facing opt level names to ORCA simple-input keywords.
_OPT_LEVEL_KEYWORDS: dict[str, str] = {
    "loose": "LooseOpt",
    "normal": "Opt",
    "tight": "TightOpt",
    "verytight": "VeryTightOpt",
}


LOOSE_OPT_PARAMETERS = {
    "optimizer": Sella,
    "store_intermediate_results": True,
    "fmax": 0.1,
    "max_steps": 100,
    "optimizer_kwargs": {
        "order": 0,
        "internal": True,
    },
}
OPT_PARAMETERS = {
    "optimizer": Sella,
    "store_intermediate_results": True,
    "fmax": 0.05,
    "max_steps": 100,
    "optimizer_kwargs": {
        "order": 0,
        "internal": True,
    },
}
TIGHT_OPT_PARAMETERS = {
    "optimizer": Sella,
    "store_intermediate_results": True,
    "fmax": 0.01,
    "max_steps": 100,
    "optimizer_kwargs": {
        "order": 0,
        "internal": True,
    },
}
EVAL_OPT_PARAMETERS = {
    "optimizer": LBFGS,
    "store_intermediate_results": True,
    "fmax": 0.01,
    "max_steps": 300,
    "optimizer_kwargs": {},
}

TS_OPT_PARAMETERS = {
    "optimizer": Sella,
    "store_intermediate_results": True,
    "fmax": 0.05,
    "max_steps": 200,
    "optimizer_kwargs": {
        "order": 1,
        "internal": True,
    },
}


def get_symm_break_block(
    atoms: Atoms,
    charge: int,
    all_electron_elements: set[str] | None = None,
) -> str:
    """
    Determine the ORCA Rotate block needed to break symmetry in a singlet.

    This is determined by taking the sum of atomic numbers less any charge (because
    electrons are negatively charged) and removing any electrons that are in an ECP
    and dividing by 2. This gives the number of occupied orbitals, but since ORCA is
    0-indexed, it gives the index of the LUMO.

    Elements in ``all_electron_elements`` (e.g. actinides with ma-def-TZVP or
    SARC basis) are treated as having no ECP, so all their electrons count.

    We use a rotation angle of 20 degrees or about a 12% mixture of LUMO into HOMO.
    This is somewhat arbitrary but similar to the default setting in Q-Chem, and seemed
    to perform well in tests of open-shell singlets.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    charge
        Net charge of the system (electrons are negatively charged).
    all_electron_elements
        Element symbols whose basis sets are all-electron (no ECP).
        ECP subtraction is skipped for these atoms.
    """
    all_electron_elements = all_electron_elements or set()
    n_electrons = sum(atoms.get_atomic_numbers()) - charge
    ecp_electrons = 0
    for at_num, symbol in zip(atoms.get_atomic_numbers(), atoms.get_chemical_symbols()):
        if symbol not in all_electron_elements:
            ecp_electrons += ECP_SIZE.get(at_num, 0)
    n_electrons -= ecp_electrons
    lumo = n_electrons // 2
    return f"%scf rotate {{{lumo-1}, {lumo}, 20, 1, 1}} end end"


def get_n_basis(atoms: Atoms) -> int:
    """
    Get the number of basis functions that will be used for the given input.

    We assume our basis is def2-tzvpd. The number of basis functions is used
    to estimate the memory requirments of a given job.

    :param atoms: atoms to compute the number of basis functions of
    :return: number of basis functions as printed by Orca
    """
    return count_basis_functions(atoms.get_chemical_symbols())


# Per-process %maxcore floor in MB. Keeps ORCA's internal allocator happy on
# def2-TZVPD-sized integrals; going below ~1500 risks buffer-shortage warnings.
_MAXCORE_FLOOR_MB = 1500
# Headroom fraction left for OS, Python workers, and ORCA scratch buffers when
# clamping to a mem_per_job_mb budget.
_MEM_BUDGET_HEADROOM = 0.85


def get_mem_estimate(
    atoms: Atoms,
    mult: int = 1,
    has_actinides: bool = False,
    cores: int = 1,
    mem_per_job_mb: int | None = None,
) -> int:
    """
    Return per-MPI-process memory in MB for ORCA's `%maxcore` directive.

    ORCA interprets `%maxcore` as memory per MPI rank, so the fit's
    total-job estimate must be divided by `cores`. When `mem_per_job_mb`
    is provided, the total is first clamped to 85% of that budget to leave
    headroom for OS, Python workers, and ORCA scratch buffers.

    A per-process floor of 1500 MB is enforced unconditionally to keep
    ORCA's internal allocator happy.

    :param atoms: atoms to compute the number of basis functions of
    :param mult: spin multiplicity of input
    :param has_actinides: whether the molecule contains actinides (forces UKS
                          scaling for singlets)
    :param cores: number of MPI ranks the job will run with
    :param mem_per_job_mb: optional total-job memory budget in MB. When set,
                           total ORCA memory is clamped to 85% of this value.
    :return: per-process `%maxcore` value in MB
    """
    nbasis = get_n_basis(atoms)
    if mult == 1 and not has_actinides:
        # RKS scaling as determined by PDB-ligand pockets in Orca6
        a = 0.0076739752343756434
        b = 361.4745947062764
    else:
        # UKS scaling as determined by metal-organics in Orca5
        a = 0.016460518374501867
        b = -320.38502508802776
    total_mb = a * nbasis**1.5 + b

    if mem_per_job_mb is not None:
        total_mb = min(total_mb, _MEM_BUDGET_HEADROOM * mem_per_job_mb)

    per_proc = int(total_mb / max(cores, 1))
    return max(per_proc, _MAXCORE_FLOOR_MB)


_EFIELD_LINE = re.compile(r"^[ \t]*EField[ \t]+([^#\n]+)", re.MULTILINE | re.IGNORECASE)


def normalize_efield(
    efield: tuple[float, float, float] | None,
) -> tuple[float, float, float] | None:
    """Field as it is written to, and read back from, an ORCA input.

    Args:
        efield: Field components (x, y, z) in atomic units, or None for no field.

    Returns:
        The three components at the 10 significant digits of the input file, or
        None.

    Raises:
        ValueError: If ``efield`` is not three finite numbers.
    """
    if efield is None:
        return None
    comps = [float(c) for c in efield]
    if len(comps) != 3 or not all(math.isfinite(c) for c in comps):
        raise ValueError(f"efield must be three finite numbers (a.u.), got {efield!r}")
    return (
        float(f"{comps[0]:.10g}"),
        float(f"{comps[1]:.10g}"),
        float(f"{comps[2]:.10g}"),
    )


def _efield_block(efield: tuple[float, float, float]) -> str:
    """ORCA ``%scf`` block for a static, homogeneous electric field.

    Args:
        efield: Field components (x, y, z) in atomic units, in the frame of the
            input geometry.

    Returns:
        The block text. ORCA merges it with the template's own ``%scf`` block.

    Raises:
        ValueError: If ``efield`` is not three finite numbers.
    """
    comps = normalize_efield(efield)
    return "%scf\n  EField " + ", ".join(f"{c:.10g}" for c in comps) + "\nend"


def read_efield(orca_inp: str | os.PathLike) -> tuple[float, float, float] | None:
    """Field of an ORCA input, as :func:`get_orca_blocks` writes it.

    Args:
        orca_inp: Path to the input file.

    Returns:
        The (x, y, z) field in atomic units, or None when the file is missing or
        has no ``EField`` line.

    Raises:
        ValueError: If the ``EField`` line does not hold three finite numbers.
    """
    try:
        with open(orca_inp) as handle:
            text = handle.read()
    except OSError:
        return None
    match = _EFIELD_LINE.search(text)
    if match is None:
        return None
    return normalize_efield(
        tuple(float(c) for c in re.split(r"[,\s]+", match.group(1).strip()))
    )


def get_orca_blocks(
    atoms: Atoms,
    mult: int = 1,
    charge: int = 0,
    nbo: bool = True,
    mbis: bool = False,
    cores: int = 12,
    opt: bool = False,
    opt_level: str = "normal",
    simple_input: str = "omol",
    scf_MaxIter: int = None,
    functional: str = "wB97M-V",
    basis: str = None,
    diis_option: str = None,
    actinide_basis: str = "ma-def-TZVP",
    actinide_ecp: str | None = None,
    non_actinide_basis: str = "def2-TZVPD",
    tight_two_e_int: bool = False,
    error_handle: bool = False,
    error_code: int = 0,
    ks_method: str | None = None,
    mem_per_job_mb: int | None = None,
    trah: bool = False,
    efield: tuple[float, float, float] | None = None,
) -> tuple[str, list[str]]:
    """Build the ORCA simple-input line and %-blocks for ``atoms``.

    ``trah=True`` removes the ``NoTRAH`` and ``NOSOSCF`` keywords that every
    template carries, so ORCA falls back to its second-order TRAH solver when
    DIIS stalls. Use it for SCFs that oscillate from the PModel guess (open-shell
    4f/5f systems); it costs nothing when DIIS converges on its own.

    Caveat: ORCA (verified on 6.1.1) switches AutoTRAH off for functionals with
    self-consistent VV10 dispersion, including the default wB97M-V ("Self-consistent
    DFT-NL dispersion not compatible with AutoTRAH"). With those functionals no TRAH
    step ever runs and the flag only drops ``NOSOSCF``, which does switch SOSCF on
    for UKS (``CNVSOSCF .... on`` in the output).

    ``efield`` adds a static, homogeneous electric field (x, y, z in atomic units,
    in the frame of the input geometry) as a second ``%scf`` block with ``EField``.
    ORCA's energy then follows E = E0 - mu.F - 0.5 F.alpha.F with F as entered, and
    the gradient includes the field term (checked on ORCA 6.0.1 with wB97M-V:
    EnGrad runs and the net force on a neutral molecule stays zero). Meant for
    finite-field single points; the pm3 template does not take it.
    """

    if opt:
        if opt_level not in _OPT_LEVEL_KEYWORDS:
            raise ValueError(
                f"Invalid opt_level {opt_level!r}. "
                f"Must be one of: {list(_OPT_LEVEL_KEYWORDS)}"
            )
        job = _OPT_LEVEL_KEYWORDS[opt_level]
    else:
        job = "EnGrad"

    if simple_input == "omol":
        simple = ORCA_SIMPLE_INPUT.copy()
        # add opt or engrad at the start
        simple.insert(0, job)
        orcablocks = ORCA_BLOCKS.copy()
        if error_handle:
            # replace with looser scf settings if error code indicates scf failure
            if error_code == -1:
                print("Using looser SCF settings due to previous SCF failure.")
                # we know it's the first block we need to modify
                orcablocks[0] = re.sub(
                    r"Convergence Tight", "Convergence Medium", orcablocks[0]
                )

    elif simple_input == "omol_base":
        simple = ORCA_SIMPLE_INPUT.copy()
        simple.insert(0, job)
        orcablocks = ORCA_BLOCKS_BASE.copy()
        if error_handle:
            if error_code == -1:
                print("Using looser SCF settings due to previous SCF failure.")
                orcablocks[0] = re.sub(
                    r"Convergence Tight", "Convergence Medium", orcablocks[0]
                )

    elif simple_input == "x2c":
        simple = ORCA_SIMPLE_INPUT_X2C.copy()
        # add as second item in list after x2c
        simple.insert(1, job)
        orcablocks = ORCA_BLOCKS_X2C.copy()

        if error_handle:
            # replace with looser scf settings and pmodel guess if error code indicates scf failure
            if error_code == -1:
                print(
                    "Using looser SCF settings due to previous SCF failure + PModel guess."
                )
                # we know it's the second block we need to modify
                orcablocks[1] = (
                    "%scf \n  Convergence Medium\n  maxiter 500\n  THRESH 1e-12\n  TCUT 1e-13\n  DIISMaxEq   7\n  Guess PModel\n Shift Shift 0.1 ErrOff 0.1 end\nend"
                )

    elif simple_input == "dk3":
        simple = ORCA_SIMPLE_INPUT_DK3.copy()
        simple.insert(1, job)

        orcablocks = ORCA_BLOCKS_DK3.copy()
        if error_handle:
            # replace with looser scf settings and pmodel guess if error code indicates scf failure
            if error_code == -1:
                print(
                    "Using looser SCF settings due to previous SCF failure + PModel guess."
                )
                # we know it's the second block we need to modify
                orcablocks[1] = (
                    "%scf \n  Convergence Medium\n  maxiter 500\n  THRESH 1e-12\n  TCUT 1e-13\n  DIISMaxEq   7\n  Guess PModel\n Shift Shift 0.1 ErrOff 0.1 end\nend"
                )

    elif simple_input == "pm3":
        if efield is not None:
            raise ValueError("efield is not supported with the pm3 template")
        # PM3 uses parameterized NDDO integrals -- no Gaussian basis, no DFT post-processing.
        # Return early before basis assembly, memory estimation, NBO, MBIS, and UKS logic.
        simple = ORCA_SIMPLE_INPUT_PM3.copy()
        simple.insert(0, job)
        orcasimpleinput = " ".join(["PM3"] + simple)
        # PM3 is debug-only with negligible memory; hardcoded per-proc 512 MB
        # is intentionally not routed through get_mem_estimate / mem_per_job_mb.
        orcablocks = [
            "%pal\n nprocs " + str(cores) + "\nend",
            "%maxcore 512",
        ]
        return orcasimpleinput, orcablocks

    # Replace DIIS with KDIIS in the simple input line if requested
    if diis_option == "KDIIS" and "DIIS" in simple:
        simple[simple.index("DIIS")] = "KDIIS"

    # Let ORCA auto-switch to the TRAH second-order solver when DIIS stalls
    # (ignored by ORCA for self-consistent VV10 functionals such as wB97M-V)
    if trah:
        simple = [kw for kw in simple if kw not in ("NoTRAH", "NOSOSCF")]

    if basis is not None:
        orcasimpleinput = " ".join([functional] + [basis] + simple)
    else:
        orcasimpleinput = " ".join([functional] + [ORCA_BASIS] + simple)

    elem_set = set(atoms.get_chemical_symbols())

    orcablocks.append("%basis")

    for elem in elem_set:
        if elem in ACTINIDE_LIST or elem in {"Ra", "Fr"}:
            if os.path.isfile(actinide_basis):
                orcablocks.append(
                    f'  GTOName      = "{actinide_basis}"      # read orbital basis'
                )

            else:
                orcablocks.append(f'  NewGTO {elem} "{actinide_basis}" end')

            if actinide_ecp is not None:
                orcablocks.append(f'  NewECP {elem} "{actinide_ecp}" end')
        else:
            if os.path.isfile(non_actinide_basis):
                orcablocks.append(f'  GTOName      = "{non_actinide_basis}"')

            else:
                orcablocks.append(f'  NewGTO {elem} "{non_actinide_basis}" end')

    orcablocks.append("end")
    orcablocks.append("%pal\n nprocs " + str(cores) + "\nend")

    # Include estimate of memory needs. `%maxcore` is per MPI rank, so divide
    # the total-job estimate by `cores` (handled inside get_mem_estimate).
    has_actinides = bool(elem_set & set(ACTINIDE_LIST))
    mem_est = get_mem_estimate(
        atoms,
        mult,
        has_actinides=has_actinides,
        cores=cores,
        mem_per_job_mb=mem_per_job_mb,
    )
    orcablocks.append(f"%maxcore {mem_est}")

    if not nbo:
        orcasimpleinput += " NONBO NONPA"
    else:
        orcablocks.append(f"{NBO_FLAGS}")

    if mbis:
        orcasimpleinput += " MBIS"

    if ks_method is not None:
        orcasimpleinput += f" {ks_method.upper()}"

    # UKS symmetry breaking for actinide singlets.
    # Actinides use all-electron basis (no ECP) — skip ECP subtraction for them.
    all_electron_elems = {
        e for e in elem_set if e in ACTINIDE_LIST or e in {"Ra", "Fr"}
    }
    needs_symm_break = mult == 1 and has_actinides

    if needs_symm_break:
        # Only add UKS keyword if not already explicitly set via ks_method
        if ks_method is None or ks_method.upper() != "UKS":
            orcasimpleinput += " UKS"
        orcablocks.append(
            get_symm_break_block(
                atoms,
                charge=charge,
                all_electron_elements=all_electron_elems,
            )
        )

    if efield is not None:
        orcablocks.append(_efield_block(efield))

    if scf_MaxIter:
        for block_line in orcablocks:
            if "maxiter 500" in block_line:
                index = orcablocks.index(block_line)
                orcablocks[index] = re.sub(
                    r"maxiter \d+", f"maxiter {scf_MaxIter}", block_line
                )
                break

    if tight_two_e_int:
        for block_line in orcablocks:
            if "THRESH 1e-12\n  TCUT 1e-13\n" in block_line:
                index = orcablocks.index(block_line)
                orcablocks[index] = re.sub(
                    r"THRESH 1e-12\n  TCUT 1e-13\n",
                    "THRESH 1e-13\n  TCUT 1e-14\n",
                    block_line,
                )
                break

    # print("orca_blocks: ", orcablocks)
    # print("orca_simple: ", orcasimpleinput)
    return orcasimpleinput, orcablocks


def write_orca_inputs(
    atoms: Atoms,
    output_directory: str,
    charge: int = 0,
    mult: int = 1,
    nbo: bool = False,
    mbis: bool = False,
    cores: int = 12,
    opt: bool = False,
    opt_level: str = "normal",
    functional: str = "wB97M-V",
    simple_input: str = "omol",
    orca_path: str = None,
    scf_MaxIter: int = None,
    actinide_basis: str = "ma-def-TZVP",
    actinide_ecp: str | None = None,
    non_actinide_basis: str = "def2-TZVPD",
    diis_option: str = None,
    tight_two_e_int: bool = False,
    error_handle: bool = False,
    error_code: int = 0,
    ks_method: str | None = None,
    mem_per_job_mb: int | None = None,
    trah: bool = False,
    efield: tuple[float, float, float] | None = None,
) -> tuple[str, list[str]]:
    """
    One-off method to be used if you wanted to write inputs for an arbitrary
    system. Primarily used for debugging.
    """

    if error_handle:
        if (
            error_code == 0
        ):  # assume this is not a fresh calc and we need to pull atoms from orca.xyz
            # read in atoms from orca.xyz in output_directory
            if os.path.exists(os.path.join(output_directory, "orca.xyz")):
                print("Reading atoms from existing orca.xyz!")
                atoms, comment = read_xyz_from_orca(
                    os.path.join(output_directory, "orca.xyz")
                )

    orcasimpleinput, orcablocks = get_orca_blocks(
        atoms=atoms,
        nbo=nbo,
        mbis=mbis,
        cores=cores,
        opt=opt,
        opt_level=opt_level,
        scf_MaxIter=scf_MaxIter,
        mult=mult,
        charge=charge,
        functional=functional,
        simple_input=simple_input,
        actinide_basis=actinide_basis,
        actinide_ecp=actinide_ecp,
        non_actinide_basis=non_actinide_basis,
        error_handle=error_handle,
        error_code=error_code,
        tight_two_e_int=tight_two_e_int,
        diis_option=diis_option,
        ks_method=ks_method,
        mem_per_job_mb=mem_per_job_mb,
        trah=trah,
        efield=efield,
    )

    # print(orcablocks)

    # mem_est = get_mem_estimate(atoms, vertical, mult)

    if orca_path is not None:
        MyOrcaProfile = OrcaProfile(command=orca_path)
    else:
        MyOrcaProfile = OrcaProfile([which("orca")])

    orca_blocks_as_str = "\n".join(orcablocks)
    # print(orca_blocks_as_str)

    calc = ORCA(
        charge=charge,
        mult=mult,
        profile=MyOrcaProfile,
        orcasimpleinput=orcasimpleinput,
        orcablocks=orca_blocks_as_str,
        directory=output_directory,
    )

    calc.write_inputfiles(atoms, ["energy", "forces"])

    return orcasimpleinput, orcablocks
