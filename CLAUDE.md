# CLAUDE.md

## Project Overview

**oact_utilities** is a Python package for running ORCA quantum chemistry calculations with a focus on actinide chemistry workflows. It provides utilities for:

- Setting up and running ORCA calculations via ASE and quacc
- Managing HPC job submission (Flux and SLURM schedulers)
- Concurrent job execution via Parsl on exclusive nodes
- Geometry optimizations using Sella
- Job status monitoring, dashboards, and analysis
- Multi-spin state calculations
- Population analysis parsing (Mulliken, Loewdin, Hirshfeld, MBIS)

**Target Audience**: Internal team use. Code should be well-documented and robust for use by multiple group members.

## Development Workflow

### Installation

```bash
pip install -e .          # Basic install
pip install -e ".[dev]"   # With dev dependencies (pytest, black, ruff, mypy, pre-commit)
```

### Pre-commit Hooks

```bash
pre-commit install        # Set up hooks (run once after cloning)
pre-commit run --all-files  # Run all hooks manually
```

Run tests before committing: `pytest tests/` - ensure all tests pass locally before pushing or opening a PR.

**Hooks that run on every commit:**

- `black` - Code formatting
- `ruff` - Linting (pycodestyle, pyflakes, isort, bugbear, pyupgrade)
- `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-added-large-files` - File hygiene

`mypy` is not a pre-commit hook; run it by hand (see Linting/Formatting).

**Manual hooks (don't block commits):**

```bash
pre-commit run --hook-stage manual pytest  # Run pytest manually
```

### Running Tests

```bash
pytest tests/
```

### Linting/Formatting

```bash
black .                   # Format code
ruff check . --fix        # Lint and auto-fix
mypy oact_utilities/      # Type check
```

## Code Style Requirements

- **Type hints**: Always use type hints for function parameters and return values
- **Docstrings**: All public functions must have docstrings (Google or NumPy style)
- **No hardcoding**: Avoid hardcoded paths, HPC configs, or system-specific values. Use parameters with sensible defaults instead
- **Formatting**: Code must pass `black` (formatting) and `ruff` (linting)
- **Imports**: Use `ruff` for import sorting (isort-compatible, configured in pyproject.toml)

## Architecture

```
oact_utilities/
├── core/orca/                  # ORCA calculator setup and recipes
│   ├── _base.py                # Base job functions (run_and_summarize, prep_calculator)
│   ├── calc.py                 # Calculator setup, ORCA block generation, templates
│   └── recipes.py              # High-level recipes (single_point, ase_relaxation, pure_ase_relaxation)
├── core/preopt/                # Optional g-xTB / MLIP pre-optimization before the ORCA step
│   ├── elements.py             # Element coverage (g-xTB Z=1-103, OAct .pt refs, registry omol refs), UnsupportedElementsError
│   ├── gxtb.py                 # run_gxtb_preopt (xtb --gxtb, restart-consistent force check)
│   ├── mlip.py                 # run_mlip_preopt (fairchem + LBFGS, model cached per process)
│   ├── runner.py               # run_preopt.py shim writer, orca.inp coordinate rewrite, PREOPT_CMD
│   └── _common.py              # PreoptResult (preopt_status.json), preopt_db_fields, geometry helpers
├── core/xtb/                   # xTB as a standalone engine (--engine xtb): GFN2-xTB / g-xTB single points
│   ├── calc.py                 # run_xtb_singlepoint (METHODS: gfn2 via --json, gxtb via text tables; SCF seeding fallback)
│   ├── parse.py                # xtbout.json or g-xTB xtb.out/charges -> XtbProps (dipole check, spin guard), xtb_db_fields
│   └── runner.py               # run_xtb.py shim writer, xtb_status.json, is_xtb_job_dir
├── utils/
│   ├── analysis.py             # ORCA output parsers (forces, SCF, energy, timings, populations)
│   ├── architector.py          # Architector CSV -> SQLite DB creation
│   ├── create.py               # ORCA input file generation (write_orca_inputs)
│   ├── hpc.py                  # HPC job file writers (Flux, SLURM)
│   ├── jobs.py                 # Job launching utilities
│   ├── status.py               # Job termination/completion checking, failure reason parsing
│   ├── scheduler.py            # Scheduler liveness checks for crash recovery (SLURM/Flux)
│   ├── an66.py                 # Actinide-66 compound utilities
│   ├── baselines.py            # Baseline calculation helpers
│   └── table_summary.py        # Data table utilities
├── workflows/                  # High-throughput workflow management
│   ├── architector_workflow.py # Workflow manager with SQLite tracking (WAL mode)
│   ├── clean.py                # Job directory cleanup utility (scratch, basis, purge failed)
│   ├── census.py               # DB-free per-job census (metal, status, energies, forces) -> parquet
│   ├── dashboard.py            # CLI dashboard for monitoring + parallel status updates
│   ├── submit_jobs.py          # Batch job submission (Traditional + Parsl modes)
│   ├── parsl_launchers.py      # Parsl Config builders (LocalProvider, SlurmProvider, PBSProProvider, Sandia variants)
│   ├── job_dir_patterns.py     # Job directory name templates (hostname/orig_index/id)
│   ├── wandb_logger.py         # Optional W&B online monitoring hooks
│   ├── README.md               # Detailed workflow documentation
│   └── QUICKSTART.md           # Quick start guide
├── launch/                     # HPC launch scripts (one per site/topology)
│   ├── run_parsl_single_node.sh           # LLNL Tuolumne, Flux LocalProvider
│   ├── run_parsl_multi_node.sh            # LLNL multi-node SLURM (SlurmProvider)
│   ├── run_parsl_multi_node_pbs.sh        # Generic PBS Pro multi-node (PBSProProvider)
│   ├── run_parsl_multi_node_sandia.sh     # Sandia CTS1/TLCC2 multi-block SlurmProvider
│   ├── run_parsl_single_node_sandia.sh    # Sandia CTS1/TLCC2 single-node LocalProvider
│   ├── run_parsl_perlmutter_{preempt,shared,regular}.sh  # NERSC Perlmutter size-banded QOS lanes
│   └── run_parsl_coordinator.sh           # Lightweight coordinator wrapper
├── scripts/                    # Campaign-specific workflow scripts
│   ├── check_census_roots.py   # Validate census roots (nesting, guess-only dirs) before a run
│   ├── run_census_all.py       # Load-balanced multi-process census on one node, then merge
│   ├── submit_census_pbs.py    # Chunk a census across a PBS Pro array job (one shard per chunk)
│   ├── collect_xtb_props.py    # Per-atom table (charges, atomic multipoles) from an --engine xtb campaign
│   ├── census_roots_final.json # ALCF Eagle root list (35 roots, ~621k job dirs)
│   ├── wave_one/               # First wave calculations
│   ├── wave_two/               # Second wave calculations
│   ├── multi_spin/             # Multi-spin state workflows
│   └── sella_test/             # Sella optimization testing
├── examples/                   # Example scripts
│   ├── architector_workflow_example.py
│   ├── wave2/                  # Wave 2 workflow examples + migration guide
│   └── an66_distance_spin_sweeps/  # AN66 dissociation curve analysis
└── docs/
    ├── parsl_integration.md    # Parsl mode technical documentation
    ├── plans/                  # Architecture decision records
    └── solutions/              # Documented bug fixes and patterns
```

## Local Development Environment

- **ORCA 6.1.0 (macOS ARM64)**: `/Users/santiagovargas/Documents/orca_6_1_0_macosx_arm64_openmpi411/orca`

## Key Dependencies

- **ORCA 6.0+**: Quantum chemistry engine (rigid requirement)
- **quacc**: Workflow management and calculator integration
- **ASE**: Atomic Simulation Environment for structure handling
- **Sella**: Geometry optimization
- **pandas**: Data analysis
- **Parsl >= 2024.1**: Concurrent job execution on HPC nodes (optional, graceful fallback)
- **wandb**: Online campaign monitoring via Weights & Biases (optional, graceful fallback). Install with `pip install wandb`. Enabled via `--wandb-project` on `submit_jobs` (Parsl mode only) and `dashboard`.
- **tqdm >= 4.0**: Progress bars for dashboard operations
- **periodictable**: Element data and actinide detection

## ORCA Templates

Five configurable templates defined in `core/orca/calc.py`:

| Template         | Use Case                  | Key Settings                                                                          |
| ---------------- | ------------------------- | ------------------------------------------------------------------------------------- |
| `omol` (default) | Standard DFT              | RIJCOSX, def2/J, DIIS, NormalConv, DEFGRID3, ALLPOP                                   |
| `omol_base`      | Difficult SCF convergence | Simplified SCF (MaxIter=600), MediumConv, fewer convergence tweaks                    |
| `x2c`            | Relativistic (actinides)  | DLU-X2C, RIJCOSX, AutoAux                                                             |
| `dk3`            | Heavy relativistic        | DKH (Douglas-Kroll-Hess), SARC/J                                                      |
| `pm3`            | Debug / fast CI runs      | PM3 semiempirical, no Gaussian basis, under 1s on small organics; no actinide support |

All templates now include `Print[ P_Hirshfeld ] 1` in the `%output` block for Hirshfeld population analysis by default.

**Additional ORCA config options:**

- `mbis=True` - append MBIS population analysis to simple input
- `nbo=True` - enable NBO analysis
- `diis_option="KDIIS"` - use KDIIS instead of DIIS for improved SCF convergence
- `opt=True` - enable geometry optimization

## HPC Systems

Three schedulers are wired into `submit_jobs.py` (`--scheduler {flux,slurm,pbspro}`) and the dashboard's `--recover-orphans` path (`--scheduler {slurm,pbspro,flux}`). Site-specific behavior (modules, partitions, MPI env, ORCA path) is selected with `--hpc-site` and a small set of overrides.

### Primary: Tuolumne (LLNL)

- Scheduler: **Flux**
- Job files: `flux_job.flux`
- Submit command: `flux batch <job_file>`
- Default conda env: `py10mpi`; default ORCA at `/usr/workspace/vargas58/orca-6.1.0-f.0_linux_x86-64/bin/orca`

### Sandia CTS1 / TLCC2 (attaway, ecl)

- Scheduler: **SLURM**, selected via `--hpc-site sandia`
- Job script writer: `write_slurm_sandia_job_file()` in `workflows/submit_jobs.py` (uses `module load`, OMPI MCA env, `--partition`)
- Defaults: account `fy250086`, qos `normal`, partition `attaway`, OpenMPI module `aue/openmpi/4.1.6-gcc-12.3.0`, ntasks-per-node 36 (CTS1) / 16 (TLCC2)
- OMPI MCA settings disable PSM2/Omni-Path: `pml=ob1`, `mtl=^psm2`, `btl=tcp,self,vader`
- Default ORCA at `/home/${USER}/orca_6_1_0_linux_x86-64_shared_openmpi418/orca` (user-installed shared build)
- Launch scripts: `launch/run_parsl_single_node_sandia.sh` (LocalProvider inside `salloc`), `launch/run_parsl_multi_node_sandia.sh` (multi-block SlurmProvider)

### NERSC Perlmutter (CPU nodes)

- Scheduler: **SLURM**, `--hpc-site perlmutter` (Parsl single-node LocalProvider only; no per-job sbatch writer)
- Node: 2x AMD EPYC 7763, 128 cores / 256 hyperthreads, 512 GB. **SLURM counts hyperthreads as CPUs**: `--cpus-per-task=60` is 30 physical cores
- Request tasks, not one fat task (`--ntasks-per-node=128 --cpus-per-task=2`): ORCA's `mpirun` takes its slot count from the SLURM task count
- Parsl's `"block"` affinity can hand two workers the two hyperthreads of one core; `_physical_core_affinity()` builds a `list:` affinity of whole physical cores from sysfs instead
- ORCA 6.1.1 shared build needs OpenMPI 4.1.x; NERSC's `openmpi` module is 5.x only, so mpirun/libmpi come from the conda env (`conda install -c conda-forge 'openmpi=4.1.*'`). The Parsl job wrapper (`orca_job_wrapper`) forces `OMPI_MCA_btl=self,tcp` on every site, overriding any launch-script `OMPI_MCA_btl`. On Perlmutter's multi-NIC nodes that TCP BTL drops local-rank connections ("unexpected IP address" in `orca.err`) and ORCA hangs forever at `ORCA STARTUP CALCULATIONS`; the lanes pin `OMPI_MCA_btl_tcp_if_include` and `OMPI_MCA_oob_tcp_if_include` to `127.0.0.1/8`, plus `pml=ob1`
- Launch scripts: `launch/run_parsl_perlmutter_{preempt,shared,regular}.sh`, one QOS per disjoint natoms band so all three run concurrently on one DB. Each preflights the mpirun version, ORCA `ldd`, and a cluster-wide `flock` mount on the DB before claiming jobs
- `$PSCRATCH` purges files unaccessed for 8 weeks: keep long-lived installs (ORCA, conda) under `/global/common/software/<project>`

### Digital Research Alliance of Canada (Fir, Trillium, Narval, Nibi, Rorqual)

- Scheduler: **SLURM**, `--hpc-site drac`, CVMFS-shared StdEnv stack, ORCA module gated by license registration
- Per-cluster storage is independent (no central shared filesystem); 3 of 5 clusters have no internet on compute nodes
- ORCA must be invoked by absolute path, never via `srun`/`mpirun` (ORCA spawns its own MPI from `%pal nprocs`)
- Trillium scheduling is whole-node only (192 cores/node) and home/project are read-only inside jobs
- Launch scripts: `launch/run_parsl_drac_{small,medium,big,huge}.sh`, `launch/run_parsl_single_node_drac.sh`, `launch/run_traditional_drac.sh`

When writing HPC utilities, support Flux, SLURM, and PBS Pro with configurable parameters and avoid hardcoding paths/accounts/modules at the call site.

**Site-specific defaults to override on first use:** Several CLI defaults are seeded with the original developer's paths/accounts and will fail elsewhere. New users must override one or more of:

- `--orca-path` -- `DEFAULT_ORCA_PATHS` in `submit_jobs.py` has user-specific paths (Flux: `/usr/workspace/vargas58/...`, Sandia: `/home/svargas/...`). Always pass `--orca-path` until the binary is in `PATH`.
- `--conda-base` -- Defaults to `/usr/WS1/vargas58/miniconda3` (LLNL Tuolumne). Override on every other site.
- `--conda-env` -- Defaults to `py10mpi`. Sandia launch scripts use `oact`. Pick whatever matches `pip install -e .` on the target host.
- `--qos` / `--account` -- Scale-out defaults `frontier` / `ODEFN5169CYFZ` are LLNL-only. Pass site-correct values or use the per-site launch scripts under `launch/` which already encode them.

### Job Submission Modes

**Traditional Mode** - submits each job as a separate Flux/SLURM batch job:

```bash
python -m oact_utilities.workflows.submit_jobs workflow.db jobs/ \
    --scheduler flux --batch-size 50 --n-cores 4
```

**Parsl Mode** - concurrent execution on an exclusive allocated node (4x throughput):

```bash
flux alloc -N 1 -n 64 -q pbatch -t 8h -B dnn-sim
python -m oact_utilities.workflows.submit_jobs workflow.db jobs/ \
    --use-parsl --batch-size 200 --max-workers 4 --cores-per-worker 16
```

**Parsl Mode (Sandia CTS1/TLCC2, multi-block SLURM)** - Parsl auto-provisions worker blocks; the coordinator only needs Python:

```bash
sbatch oact_utilities/launch/run_parsl_multi_node_sandia.sh
# or, inside an interactive allocation:
salloc -N1 -p attaway -A fy250086 -t 8:00:00 && \
    bash oact_utilities/launch/run_parsl_single_node_sandia.sh
```

See `docs/parsl_integration.md` for full Parsl architecture details.

### Pre-optimization (g-xTB / MLIP)

`--preopt gxtb|mlip` relaxes each geometry on the worker before the unchanged ORCA or Sella step: a generated
`run_preopt.py` writes `preopt.xyz` and `preopt_status.json` and rewrites the `*xyz` block of `orca.inp`. Job-file
writers prepend `PREOPT_CMD`; the Parsl `orca_job_wrapper` runs the shim first. Default off.

- Element coverage is checked at submit time from the DB `elements` column and again on the worker. An MLIP never raises on an untrained element, so coverage comes from its energy references (OAct `.pt`: Z=1-103 except Rn; registry omol models such as UMA: Z=1-83, no actinides; g-xTB: Z=1-103).
- Failed pre-opt: `--preopt-on-fail fail` (default) stops before ORCA and `check_job_termination()` reads `preopt_status.json` as failed; `continue` runs ORCA on the raw geometry.
- g-xTB is a separate xtb build (grimme-lab/g-xtb `binaries/`); macOS needs `xattr -dr com.apple.quarantine`. Pass `--gxtb-path`; never rely on a scratch location that purges.
- Use the pinned black from `pre-commit run black --files ...`, not a bare `black .`/`ruff --fix` over directories: the local CLI versions reformat unrelated files.

### xTB engine (GFN2-xTB / g-xTB single points)

`--engine xtb` runs one xtb single point per structure in place of ORCA (Parsl mode only): a generated
`run_xtb.py` runs xtb inside `xtb_run/` and writes `xtb_props.json` (Mulliken charges, cumulative
atomic dipoles and quadrupoles, energy, gap) and `xtb_status.json`. Default is `--engine orca`.

- One database per engine: a row has one status. Build two DBs from one source and join on `orig_index`.
- `run_xtb.py` marks an xTB job directory; `check_job_termination()` grades it from `xtb_status.json` before any
  ORCA check. Raw xtb files stay in `xtb_run/` because the generic scan reads any `*out` file in the job dir.
- Every job stores `dipole_check_au` (`sum(q_i r_i + mu_i)` against xtb's molecular dipole, e*Bohr); above the
  size-scaled `dipole_check_limit_au` (`1e-4 e * sum_i|r_i - centroid|`) the job is failed. A fixed limit fails
  good GFN2 jobs: printed charges and dipole agree only to the SCF convergence (up to 1.5e-2 e*Bohr at 100 atoms).
  Units: charges e, dipoles e*Bohr, quadrupoles e*Bohr^2 in the order xx, xy, yy, xz, yz, zz.
- SCF runs at xtb's default accuracy. `--acc 0.01` left 51 of 211 g-xTB jobs on actinide complexes unconverged
  at 250 cycles; the default leaves 3 (local rerun). The price is mEh-level looser energies on those hard cases (docs/xtb_engine.md).
- `--xtb-method gfn2` (default) covers Z = 1-86 without the lanthanides (4f in core, so a DFT multiplicity gives
  wrong charges with status ok) and reads `xtbout.json`. `--xtb-method gxtb` covers Z = 1-103
  (actinides) and needs the g-xTB build of xtb; `xtb --gxtb --json` writes no `xtbout.json`, so charges come from
  the `charges` file and atomic dipoles / quadrupoles from the `--verbose --quadrupole` tables in `xtb.out`
  (6 and 4 decimals). One database per method.
- Unsupported elements are refused twice: the submit aborts on the `elements` column (or skips the rows with
  `--skip-unsupported`, leaving them `to_run`), and the worker re-checks the geometry and fails the job.
- Spin guard: without `--uhf`, xtb runs an odd-electron structure labelled singlet as a doublet and exits 0. The
  parsers compare xtb's unpaired-electron count with `mult - 1` and fail the job on a mismatch.
- The "total" row of the g-xTB quadrupole table is not a valid molecular quadrupole (off-diagonals do not rotate
  as a tensor); only per-atom values are stored.
- `scripts/collect_xtb_props.py <db> <root> -o props.parquet` writes one row per atom.

### ORCA Memory Sizing

ORCA interprets `%maxcore` as memory **per MPI rank**, not per job. `get_mem_estimate()` in `core/orca/calc.py` returns a per-process value with a 1500 MB floor. Pass `--mem-per-job MB` on `submit_jobs` to clamp total job memory to 85% of a budget; recommended on memory-constrained nodes:

- Sandia CTS1 (attaway, ~64 GB/node, 36 cores): `--mem-per-job 60000`
- Sandia TLCC2 (~32 GB/node, 16 cores): `--mem-per-job 30000`
- Tuolumne / large-memory nodes: leave unset

The PM3 debug path bypasses this and uses `%maxcore 512`.

## Workflow Database Schema

SQLite table `structures` with WAL mode for concurrent access:

| Column          | Type       | Notes                                                                                             |
| --------------- | ---------- | ------------------------------------------------------------------------------------------------- |
| `id`            | INTEGER PK | Auto-increment                                                                                    |
| `orig_index`    | INTEGER    | Original CSV row (indexed)                                                                        |
| `elements`      | TEXT       | Semicolon-separated element symbols                                                               |
| `natoms`        | INTEGER    | Atom count                                                                                        |
| `status`        | TEXT       | Job status (indexed):`to_run`, `running`, `completed`, `failed`, `timeout`                        |
| `charge`        | INTEGER    | Molecular charge                                                                                  |
| `spin`          | INTEGER    | Spin multiplicity (2S+1), read directly from CSV - no internal conversion from unpaired electrons |
| `geometry`      | TEXT       | XYZ string (**heavy** - exclude with `include_geometry=False`)                                    |
| `job_dir`       | TEXT       | Path to job directory                                                                             |
| `max_forces`    | REAL       | Max gradient (Eh/Bohr)                                                                            |
| `scf_steps`     | INTEGER    | Total SCF iterations                                                                              |
| `final_energy`  | REAL       | Final energy (Hartree)                                                                            |
| `wall_time`     | REAL       | Wall time in seconds                                                                              |
| `n_cores`       | INTEGER    | CPU cores used                                                                                    |
| `n_basis`       | INTEGER    | Basis-function count (derived from `elements` at insert; drives memory/worker sizing)             |
| `force_max`     | REAL       | Largest per-atom gradient norm from `.engrad` (Eh/Bohr) -- the quantity the dataset filter thresholds |
| `num_electrons_scf` | INTEGER | Exact SCF electron count from the `NEL` line (ECP-aware)                                       |
| `s_squared`     | REAL       | `<S^2>` expectation value (from `generator_metrics.json`)                                         |
| `n_alpha` / `n_beta` | REAL  | Grid-integrated alpha / beta electron densities                                                    |
| `homo_lumo_gap_alpha` / `homo_lumo_gap_beta` | REAL | Per-spin HOMO-LUMO gaps (Eh)                                                 |
| `exchange_deviation` | INTEGER | 1 when the output carried the exchange-deviation warning                                         |
| `orca_parser_version` | INTEGER | qtaim parser version that produced the quality scalars (1 = alpha channel only)                 |
| `preopt_method` / `preopt_converged` | TEXT / INTEGER | Pre-optimizer (`gxtb`/`mlip`) and whether it reached `--preopt-fmax`; NULL without `--preopt` |
| `preopt_fmax` / `preopt_energy_ev` / `preopt_rmsd` / `preopt_seconds` | REAL | Measured fmax (eV/Angstrom), pre-opt energy (eV, not DFT), RMSD from input (Angstrom), wall time (s) |
| `engine`        | TEXT       | Calculation engine: NULL means ORCA, `xtb` for `--engine xtb` rows (`final_energy` is then GFN2-xTB or g-xTB) |
| `error_message` | TEXT       | Error message if failed                                                                           |
| `fail_count`    | INTEGER    | Failures + timeouts (not raised on reset)                                                              |
| `worker_id`     | TEXT       | Scheduler job ID owning this molecule (SLURM/Flux ID), used for crash recovery                    |

**Performance notes:** Always use `include_geometry=False` or `_LIGHT_COLS` when you don't need XYZ coordinates. Push `LIMIT` into SQL, never slice in Python.

**Basis-function count (`n_basis`)**: memory scales as `n_basis**1.5`, so the basis count is the
real cost driver -- `natoms` is a poor proxy (9 basis functions for H, 105 for an actinide). The
per-element table lives in `utils/basis.py` (`BASIS_DICT`, `count_basis_functions()`); `calc.py`
re-exports `BASIS_DICT` and `get_n_basis()` delegates to it. The table is validated against real
ORCA outputs in `tests/test_basis.py` (NpF3: 225 predicted vs 223 reported).

`_insert_row()` derives `n_basis` from `elements` automatically, so every workflow DB carries it.
Inspect the distribution with `dashboard.py --show-basis` before choosing `--max-workers` /
`--cores-per-worker`; fill it in on older databases with `dashboard.py --backfill-basis`.

**Caveat:** the count assumes the default basis (`ma-def-TZVP` + `def-ECP` for actinides,
`def2-TZVPD` otherwise) and the column records no basis provenance. A campaign run with
`--simple-input x2c` (AutoAux) or `dk3` (SARC), or with `--actinide-basis` /
`--non-actinide-basis` overridden, stores a count for the default basis, not the one it ran.
For `--simple-input pm3` (semiempirical, no Gaussian basis) `n_basis` is meaningless -- that
path bypasses `get_mem_estimate` and hardcodes `%maxcore 512` anyway.

**Quality scalars (`force_max`, `s_squared`, ...)**: the DB stores the
*measurements*, never the pass/fail verdict. The filter rules live in
`census.quality_filter` and run at display time, so changing a threshold or a
check regrades every historical row for free -- no migration, no backfill pass,
and no rows left graded under rules nobody remembers. `dashboard.py
--show-quality` prints the two live signals that matter during a campaign: the
per-atom force distribution (mean / median / p95 / max, and the fraction at or
above `--force-thresh`) and the spin-contamination deviation
`|<S^2> - S(S+1)|` against its element-dependent cutoff, split by metal class.

The scalars are promoted out of the `generator_data` JSON blob into columns at
extraction time on purpose: the blob is ~3 KB for a small molecule and grows
per atom, so re-parsing it on every dashboard call would mean a multi-GB scan at
campaign scale. Rows written before these columns existed have
`orca_parser_version IS NULL` and are re-extracted automatically on the next
`--extract-metrics`; `s_squared` and friends additionally need
`qtaim_generator` installed.

Parsl mode fills all of this **on the fly**: the completion loop in
`submit_jobs.py` writes the scalars alongside `generator_data` as each job
finishes, so `--show-quality` is live during a campaign with no extra pass.
Traditional (per-job batch) mode extracts no metrics inline by design -- the
dashboard does it afterward. Both metric writers (`_write_job_update` in Parsl
mode and `update_job_metrics_bulk`) iterate one tuple, `_METRIC_COLUMNS` in
`architector_workflow.py`; add a new metric there and both pick it up. Two
hand-kept lists is how `generator_data` was once silently dropped.

## Job Status Lifecycle

```
TO_RUN -> RUNNING -> COMPLETED
                  -> FAILED -> (reset) -> TO_RUN
                  -> TIMEOUT -> (reset) -> TO_RUN
```

- **TO_RUN**: Ready for submission
- **READY**: Legacy alias, auto-migrated to TO_RUN on database open
- **RUNNING**: Submitted and executing on HPC (has `worker_id` set to scheduler job ID)
- **COMPLETED**: Successfully finished (verified by content check)
- **FAILED**: Crashed or error detected
- **TIMEOUT**: No updates for 6+ hours (configurable via `hours_cutoff`)

Status detection in `check_file_termination()` uses **content-based checks first** (priority), then file-age heuristic:

1. Check last 10 lines for `ORCA TERMINATED NORMALLY` -> completed
2. Check for `aborting the run` or `Error` -> failed
3. If file older than `hours_cutoff` -> timeout
4. Otherwise -> still running

## Common Tasks for Claude

### 1. High-Throughput Workflows

Managing large-scale architector calculation campaigns. Key files:

- `oact_utilities/workflows/architector_workflow.py` - Workflow manager with SQLite tracking
- `oact_utilities/workflows/dashboard.py` - CLI dashboard for monitoring jobs
- `oact_utilities/workflows/submit_jobs.py` - Batch job submission (Traditional + Parsl)
- `oact_utilities/utils/architector.py` - Database creation from CSV files

**Quick example:**

```python
from oact_utilities.utils.architector import create_workflow_db
from oact_utilities.workflows import ArchitectorWorkflow, JobStatus

db_path = create_workflow_db(
    csv_path="architector_output.csv",
    db_path="workflow.db",
    geometry_column="aligned_csd_core",
)

with ArchitectorWorkflow(db_path) as wf:
    ready = wf.get_jobs_by_status(JobStatus.TO_RUN, include_geometry=False)
    print(f"{len(ready)} jobs ready")
```

See `oact_utilities/workflows/QUICKSTART.md` for details.

### 2. HPC Job Submission

Creating job submission scripts from custom datasets:

- `oact_utilities/utils/hpc.py` - Job file writers (Flux, SLURM)
- `oact_utilities/utils/jobs.py` - Job launchers
- `oact_utilities/workflows/submit_jobs.py` - Batch submission (Traditional + Parsl modes)
- `oact_utilities/launch/` - Shell scripts for launching Parsl on HPC

**Submit CLI reference:**

```bash
python -m oact_utilities.workflows.submit_jobs <db> <root_dir> [options]

# Scheduler options
--scheduler {flux,slurm,pbspro}   --batch-size N
--n-cores 4                       --n-hours 2
--queue pbatch                    --allocation dnn-sim
--max-fail-count 3                # Skip jobs that failed N+ times
--max-atoms N                     # Only submit molecules with natoms <= N (stratify by size)

# Common per-site overrides (often required on a new cluster)
--orca-path /path/to/orca         # Override scheduler-keyed default in DEFAULT_ORCA_PATHS
--conda-env py10mpi               # Conda env name in worker_init / job script
--conda-base /path/to/miniconda3  # Conda root (Parsl worker_init)
--ld-library-path PATH            # Override LD_LIBRARY_PATH in generated job scripts
--job-dir-pattern '{hostname}_job_{orig_index}'   # Template for job directory names
--job-prefix campaignA            # Stable prefix prepended to job_dir (survives requeues)
--reroot                          # Ignore stored job_dir, rebuild from <root_dir>
--dry-run                         # Prepare jobs but do not submit

# HPC site profile (SLURM only)
--hpc-site {default,sandia,drac,perlmutter}  # Selects job-script writer + worker_init
--partition PART                  # Sandia: SLURM partition (default: attaway)
--openmpi-module MOD              # Sandia: OpenMPI module (default: aue/openmpi/4.1.6-gcc-12.3.0)

# Parsl mode (any scheduler)
--use-parsl                       --max-workers 4
--cores-per-worker 16             --job-timeout 7200
--clean-on-complete               # Inline clean.py --clean-all per completed job
--purge-on-fail                   # Inline clean.py --purge-failed per failed job
--no-parsl-monitoring             # Skip MonitoringHub / monitoring.db

# Parsl scale-out (--use-parsl --scheduler slurm|pbspro)
--nodes-per-block 1               --max-blocks 10
--init-blocks 2                   --min-blocks 1
--walltime-hours 2                --cpus-per-node N
--qos frontier                    --account ODEFN5169CYFZ
--mpirun-path /path/to/mpirun     # Parsl, --hpc-site default: override mpirun discovery

# W&B online monitoring (Parsl mode only, optional)
--wandb-project PROJECT           --wandb-run-name NAME
--wandb-run-id ID

# ORCA config
--functional wB97M-V              --simple-input {omol,omol_base,x2c,dk3,pm3}
--actinide-basis ma-def-TZVP      --non-actinide-basis def2-TZVPD
--actinide-ecp def-ECP            # Pass 'none' (case-insensitive) to disable the ECP
--scf-maxiter N                   --ks-method {rks,uks,roks}
--optimizer {orca,sella}          --opt-level {loose,normal,tight,verytight}
--fmax 0.05                       # Sella force convergence threshold (eV/Angstrom)
--max-opt-steps N                 # Sella max steps (default: 100)
--save-all-steps                  # Sella: keep per-step ORCA outputs for replay/debug
--nbo                             --mbis             --kdiis
--mem-per-job MB                  # Total-job memory clamp; sizes %maxcore per MPI rank

# Pre-optimization before ORCA (optional; see docs/preopt.md)
--preopt {gxtb,mlip}              --preopt-fmax 0.05   # eV/Angstrom
--preopt-max-steps 200            --preopt-on-fail {fail,continue}
--gxtb-path /path/to/xtb          # g-xTB build of xtb (--preopt gxtb)
--mlip-checkpoint PATH_OR_NAME    --mlip-device {cpu,cuda}   # --preopt mlip
--skip-unsupported                # Skip rows whose elements the pre-optimizer cannot handle (default: abort)

# xTB engine: GFN2-xTB or g-xTB single points instead of ORCA (Parsl mode only; see docs/xtb_engine.md)
--engine {orca,xtb}               --xtb-method {gfn2,gxtb}   # gxtb: Z = 1-103, lanthanides and actinides
--xtb-path /path/to/xtb           # default: --gxtb-path, then xtb on PATH
--xtb-grad                        # also store the gradient
```

### 3. Job Monitoring & Dashboards

Status checking and visualization of running jobs:

- `oact_utilities/workflows/dashboard.py` - Workflow dashboard with parallel status updates
- `oact_utilities/utils/status.py` - Job termination/completion checks
  - `check_file_termination()` - Content-based status detection (1=completed, 0=running, -1=failed, -2=timeout)
  - `parse_failure_reason()` - Extract failure reason from last lines of ORCA output (shared by clean.py and dashboard)
  - `_read_last_lines()` - Efficient tail-read helper using `deque(f, maxlen=N)`
- `oact_utilities/utils/analysis.py` - Results parsing (forces, SCF, energies, timings, populations)

**Dashboard CLI reference:**

```bash
python -m oact_utilities.workflows.dashboard <db> [options]

# Display options
--show-metrics               # Force, SCF, energy, timing statistics
--show-failed                # Failed jobs with error messages
--show-timeout               # Timeout jobs
--show-ready                 # Jobs ready to run
--show-running               # Currently running jobs
--show-chronic-failures N    # Jobs failed N+ times
--show-basis                 # Basis-function distribution (drives memory/worker sizing)
--show-quality               # Per-atom force distribution + spin contamination (completed jobs)
--force-thresh EV_ANG        # fmax cutoff for --show-quality (default: 50 eV/Angstrom)

# Status updates
--update <job_dir>           # Scan directory for completions
--extract-metrics            # Extract metrics for completed jobs during --update
--recompute-metrics          # Re-extract metrics for ALL completed jobs
--recheck-completed          # Re-verify completed jobs
--unzip                      # Handle gzipped outputs (quacc)
--backfill-basis             # Fill NULL n_basis from `elements` (pre-n_basis databases)

# Status management
--reset-failed               # Reset failed -> TO_RUN; next submit reruns them (old output -> failed_attempt_N/)
--reset-timeout              # Reset timeout -> TO_RUN; check the old job is really dead first (README)
--reset-missing <job_dir>    # Reset jobs with missing directories -> TO_RUN
--fix-unlinked <job_dir>     # Repair NULL job_dir: auto-link directories or reset to TO_RUN
--include-timeout-in-reset   # Reset both failed and timeout
--max-retries N              # Only reset jobs with fail_count < N

# Crash recovery
--recover-orphans                 # Detect jobs orphaned by dead scheduler allocations
--scheduler {slurm,pbspro,flux}   # Scheduler type (required with --recover-orphans)

# Performance
--debug N                    # Limit to N jobs for testing
--workers N                  # Parallel workers for metrics extraction
--profile                    # Profile metrics extraction bottlenecks
--hours-cutoff H             # Hours before job is considered timed out (default: 24)

# W&B online monitoring (optional, requires pip install wandb)
--wandb-project PROJECT      # W&B project name (enables logging)
--wandb-run-name NAME        # W&B run display name (default: db filename stem)
--wandb-run-id ID            # Resume an existing W&B run (share run with submit_jobs)
```

### 3b. Job Directory Cleanup

Removing scratch files from completed job directories:

- `oact_utilities/workflows/clean.py` - Cleanup utility (standalone CLI)

**Cleanup CLI reference:**

```bash
python -m oact_utilities.workflows.clean <db> <root_dir> [options]

# Action flags (at least one required)
--clean-tmp             # Remove .tmp, .core, .ges, orca_tmp_*/ from completed jobs
--clean-bas             # Remove .bas, .bas[N] from completed jobs
--clean-all             # Both --clean-tmp and --clean-bas
--purge-failed          # Purge failed jobs (write .do_not_rerun.json marker, delete contents)
--purge-incomplete      # Full-purge running/to_run/timeout dirs confirmed incomplete by
                        # on-disk content (1=completed protected, -1=failed skipped,
                        # 0/-2 purged). Writes .do_not_rerun.json marker. Runs --validate-db first.
--validate-db           # DB<->folder sanity check (elements + atom count) on a stratified
                        # sample; hard-aborts on mismatch or too few verifiable rows. Exits
                        # non-zero on failure. Implied by --purge-incomplete.

# Execution
--execute               # Actually delete (default: dry-run preview)
--skip-validation       # (alias --force) Bypass the --purge-incomplete validation gate (loud warning)
--reroot                # Resolve each job to <root_dir>/<basename> instead of its stored
                        # job_dir. Use when the corpus was moved to a new root after
                        # submission (stored paths stale, leaf dir names preserved).
                        # Basename-based (pattern-independent); applies to all phases AND
                        # the --validate-db gate; writes nothing to the DB.

# Performance / output
--workers N             # Parallel workers (default: 4)
--debug N               # Limit to N jobs
--verbose / -v          # Per-file listings
--hours-cutoff H        # Timeout threshold for revalidation (default: 24)
```

Each phase prints a skip breakdown (`dir_missing` / `escapes_root` / `null_job_dir`)
when rows cannot be mapped to a directory, so a coverage gap is never silent. A large
`dir_missing`/`escapes_root` count means the stored `job_dir` paths no longer match
the directories on disk -- run `python -m oact_utilities.workflows.diagnose_coverage <db>
<root>` to confirm, then re-run clean with `--reroot`.

**Final-home reclamation (post-transfer to ALCF):** `--purge-incomplete` and
`--validate-db` are for FINAL cleanup of a completed/transferred corpus, **not
for an ongoing campaign**. They act on jobs the DB still calls
`running`/`to_run`/`timeout` -- during an active campaign those statuses mean "in
flight", so purging them would destroy live or pending work. Only run them when
the campaign is finished and nothing is executing. To reclaim space from leftover
non-corpus jobs after a dataset+DB are moved to their final home, first reconcile
completed status from content, then validate, dry-run, and execute:

```bash
python -m oact_utilities.workflows.dashboard final.db --update jobs/ --recheck-completed --unzip
python -m oact_utilities.workflows.clean final.db jobs/ --validate-db
python -m oact_utilities.workflows.clean final.db jobs/ --clean-all --purge-failed --purge-incomplete
python -m oact_utilities.workflows.clean final.db jobs/ --clean-all --purge-failed --purge-incomplete --execute
```

The per-job content check is the real safety net: a `running`/`timeout` row whose
output actually terminated normally is **protected** (kept in the corpus) even if
the DB<->folder mapping is imperfect. clean.py never writes the DB.

**Moved corpus (stored `job_dir` no longer matches disk):** if the corpus was
transferred to a new root after submission, the DB's stored `job_dir` paths are
stale and clean would skip those jobs (visible in the per-phase skip breakdown).
Add `--reroot` to every clean invocation above so each job resolves to
`<root>/<basename>` instead; it is basename-based (pattern-independent) and also
reroots the `--validate-db` gate. Writes nothing to the DB, so the stored column
stays as-is -- rerooting is per-run only.

### 3c. Corpus Census (DB-free, metal-aware)

Running count of what a job-directory corpus contains, keyed on metal class,
reconstructed entirely from files on disk:

- `oact_utilities/workflows/census.py` - one flat table per run (one row per job dir)

The column set is the union of what `notebooks/baseline_profiling_actinides.ipynb`
and `notebooks/check_initial_dbs_oact.ipynb` consume, minus what only a workflow
DB can supply (`id`, `fail_count`, `worker_id`, `generator_data`, `source_db`).
`orig_index` survives only when the directory name encodes it.

**Where each column comes from:**

| Source | Columns | Cost |
| ------ | ------- | ---- |
| directory name | `orig_index` | free |
| `orca.inp` (or `.inp.gz`) | `elements`, `formula`, `natoms`, `charge`, `spin`, `n_basis`, `metal`, `metal_class`, `ligand_elements`, `n_ligand_types`, `functional`, `simple_input`, `nprocs_requested` | free |
| `.do_not_rerun.json` | `marker`, `purge_type`, and the `failure_reason` / `scf_steps` recorded before the purge | free |
| `orca.out` (or `.out.gz`) | `status`, `termination_code`, `failure_reason`, `scf_steps`, `wall_time`, `n_cores`, `final_energy`, `max_forces`, `num_electrons_scf`, `sella_steps`, `metal_{mulliken,loewdin}_{charge,spin}`, `charge_conserved`, `spin_conserved` | expensive; uses the `orca_metrics.json` cache |
| `orca.engrad` (or `.engrad.gz`) | `engrad_energy`, `force_{max,mean,median}`, `metal_force`, `ligand_force_{max,mean}`, `n_neighbors`, `neighbor_force_{max,mean}`, `frac_conv_{tight,normal,loose}` | cheap |
| `generator_metrics.json` | `s_squared`, `n_alpha`, `n_beta`, `homo_lumo_gap_{alpha,beta}`, `exchange_deviation`, `orca_parser_version`, and the derived `quality_pass` / `quality_reason` | cheap (one small JSON); never triggers a qtaim parse |

**Census CLI reference:**

```bash
python -m oact_utilities.workflows.census <root> [<root> ...] -o out.parquet [options]

# Roots
--roots-file PATH        # JSON array or one path per line, instead of / alongside positionals

# Output
-o PATH                  # required
--format {parquet,sqlite,csv}   # default parquet; falls back to sqlite without pyarrow
--chunk-size N           # rows buffered before each flush (default: 20000)

# What to extract (all three tiers are ON by default)
--no-forces              # skip orca.engrad (no energies/forces/neighbor stats)
--no-metrics             # skip the full orca.out read (no scf_steps/wall_time/n_cores/populations)
--no-quality             # skip generator_metrics.json and the dataset quality filter
--force-thresh EV_ANG    # quality filter fmax cutoff (default: 50 eV/Angstrom)
--recompute              # bypass each job's orca_metrics.json cache
--neighbor-cutoff ANG    # metal coordination radius (default: 4.0)

# Performance / output
--workers N              # parallel scan threads (default: 8)
--hours-cutoff H         # running-vs-timeout threshold (default: 24)
--top N                  # failure reasons to list (default: 15)
--debug N                # limit to first N job dirs per root

# Merge shards from parallel runs (positionals become parquet files/dirs/globs)
--merge                  # concatenate census shards instead of scanning job dirs
```

**Running in parallel, then merging.** Separate census processes on separate
roots are safe to run concurrently: each writes its own output, and the only
files census touches inside a corpus are the per-job `orca_metrics.json` caches,
written via temp + atomic rename. Do NOT point two processes at the *same* root
-- the cache temp file name is fixed per job dir, so concurrent scanners of one
directory can lose a cache write (harmless but wasteful).

```bash
# one process per root, in parallel
for r in chunk00 chunk01 chunk02 chunk03; do
    python -m oact_utilities.workflows.census /scratch/jobs_parsl/$r \
        -o /scratch/census/$r.parquet --workers 8 > /scratch/census/$r.log 2>&1 &
done
wait

# then combine into one table (reprints the combined running count)
python -m oact_utilities.workflows.census --merge /scratch/census \
    -o /scratch/census_combined.parquet
```

Merging is a plain concatenation because `census_schema()` is declared up front
rather than inferred from data -- an all-null column in one shard cannot come
back with a different type and break the merge. Shards stream in record batches:
800k rows across 8 shards merges in ~14 s at ~0.9 GB peak RSS (0.63 GB at 200k;
0.23 GB is the interpreter/import floor). `--merge` also accepts explicit files
and globs, and can write `--format sqlite`/`csv`.

**Duplicate detection.** Both scanning and merging track repeated `job_dir`
values and print a loud warning when any are found. This catches the two ways
counts get silently inflated: overlapping roots (one nested inside another) and
a merge that re-ingested a shard -- notably `--merge <dir>` on a directory that
already holds a previous merge output. Keep merge outputs outside the shard
directory. The `root` column survives a merge, so a combined table can still be
grouped per source root.

**Dataset quality filter.** `census.quality_filter()` mirrors `quality_filter`
in `data/v4_model_dev/build_dataset.py` (same checks, same order, same
thresholds), so a census predicts how much of a corpus survives into a training
set without exporting it first. Per completed job it records `quality_pass` and,
on a failure, the `quality_reason` the dataset build would attribute; the
running count prints pass rate, reason breakdown, and pass rate per metal class.
Three caveats:

- fmax uses `force_max` (the `orca.engrad` per-atom norm) converted with
  `EH_BOHR_TO_EV_ANG`, so `--no-forces` grades everything `missing: forces`.
- the HOMO-LUMO check sees only the spin channels `generator_metrics.json`
  recorded, which depends on `orca_parser_version`. Version 2 reads both spin
  blocks and supplies `homo_lumo_gap_eh_{alpha,beta}`. Version 1 (an unstamped
  cache) read only `SPIN UP ORBITALS`, so its flat `homo_lumo_gap_eh` is the
  alpha gap and a beta-only aufbau violation is invisible; census reads the flat
  key only in that case and the running count says how many rows were graded
  that way. Note the flat key changed meaning in version 2 -- it is the
  spin-agnostic frontier (lowest virtual over both channels minus highest
  occupied over both), not alpha -- so it must never be read as alpha on a
  stamped cache. Refresh a version 1 job with
  `parse_generator_data(recompute=True)`.
- the energy/linref filter is not reproducible per job: it needs a fit over the
  whole set.

A corpus whose campaign ran without `qtaim_generator` installed has no
`generator_metrics.json` files and grades as `missing: s_squared`. Census only
reads that cache, it never creates it -- generating one is a second full read of
`orca.out` per job, via `analysis.parse_generator_data`.

**Purged jobs are `failed`, not `to_run`.** When a job carries a
`.do_not_rerun.json` marker (written by `clean.py --purge-failed` or
`merge_job_roots.py`) its ORCA output has usually been deleted, so a naive
content check reads it as never-run. Census matches the dashboard instead and
treats the marker as an override: marker + not-completed becomes `failed`, and
the `failure_reason` / `scf_steps` the marker preserved from before the purge
are recovered into those columns. `purge_type` records why it was purged
(`failed`, `incomplete_archive`). A normally-terminated `orca.out` always wins
-- the merge tooling never marks a completed dir, and if a stale marker is there
anyway the output is its own proof. Without this override a purged corpus
overstates pending work by however many jobs were purged (23,956 dirs in one
real root, of which only 5,804 still held output).

**`orca_atom<N>.out` is not job output.** It is ORCA's atomic SCF initial-guess
artefact. `utils.status._ORCA_ATOM_RE` excludes it, so a directory holding
nothing but abandoned guess scratch is correctly `to_run` with no composition,
not a finished job. Any external tooling that scans for `*.out` must apply the
same exclusion or it will count these as real.

**Metal classification** is two-way and tiered. `metal_class` is `actinide`
(Ac-Lr, matching `ACTINIDE_LIST` and `stratify_lanes.py:is_actinide`) or
`non_actinide`. `pick_metal()` scans metal tiers in priority order (actinide,
heavy p-block Po-Ra, lanthanide, d-block, other metal) and takes the highest-Z
member of the first tier present, so a heavy ligand atom (Bi, Pb, Te) can never
outrank the real centre the way a plain highest-Z scan would.

**Two force columns, different quantities:** `max_forces` is what the workflow
DB stores (ORCA's reported MAX gradient *component*, or Sella's final fmax),
so it lines up with the notebooks' DB-sourced plots. `force_max` is the largest
per-atom gradient *norm* from `orca.engrad`, matching the `force_baselines`
tables. `max_forces` falls back to `force_max` when the output reported none;
`final_energy` falls back to `engrad_energy` the same way. Both are Eh/Bohr;
multiply by `EH_BOHR_TO_EV_ANG` (51.42206313) for eV/Angstrom.

**Basis table import is branch-tolerant.** `census.count_basis()` sums
`BASIS_DICT`, imported from `utils/basis.py` when that module exists and from
`core/orca/calc.py` otherwise. Branches that have not split the table out of
`calc.py` would otherwise fail at import. The two tables are identical
(118 elements, verified equal), so `n_basis` is the same either way.

**Running it at corpus scale.** Three helpers live in `oact_utilities/scripts/`:

```bash
# 1. Validate the roots FIRST. Census reads the IMMEDIATE subdirectories of a
#    root, so a root that nests its job dirs under jobs_parsl/ silently yields
#    zero jobs. Writes a corrected list.
python oact_utilities/scripts/check_census_roots.py roots.json --write-fixed roots_fixed.json

# 2. One node, N processes, load-balanced by job count, then merged.
python oact_utilities/scripts/run_census_all.py roots_fixed.json \
    --outdir $HOME/census_out --workers 32 --clean-shards

# 3. Or spread the same roots across a PBS Pro array job (much faster: this
#    workload is Lustre-bound, so throughput scales with nodes, not cores).
python oact_utilities/scripts/submit_census_pbs.py roots_fixed.json \
    -A myproject -q prod --chunks 16 --workers 32 --walltime 04:00:00
qsub -J 0-15 $HOME/census_out/census_chunk.pbs
python -m oact_utilities.workflows.census --merge $HOME/census_out/shards \
    -o $HOME/census_out/census_combined.parquet
```

Both runners bin-pack roots into equal-size groups (root sizes span 60 to 45k
job dirs, so naive grouping leaves one process running hours after the others),
refuse to start when a root does not exist, and warn on stale shards. Shard
names are derived from enough path components to be unique -- two roots sharing
their last two components (`oact/nonact_4_06/jobs_parsl` and
`BLASTNet/nonact_4_06/jobs_parsl`) would otherwise write the same file, and the
SQLite sink unlinks on open, so one process would destroy the other's output.

**Measured on ALCF Crux (Lustre, `/lus/eagle`), 621k job dirs across 35 roots:**
~1.6 jobs/s per process from a login node, ~11 jobs/s aggregate over 8
processes, i.e. ~16 h for a cold pass. Local-SSD benchmarks (83 jobs/s per
process) overstate Lustre throughput by 5-15x -- do not size a run from them.
Prefer compute nodes over a login node and raise `--workers` well past 8; the
work is I/O bound, not CPU bound.

**Performance:** measured on 2000 gzipped quacc job dirs (~4 MB decompressed
`orca.out` each) at 8 workers: ~83 jobs/s cold, ~2100 jobs/s once the
`orca_metrics.json` caches are warm. Status is taken from the cached
`termination_status` rather than re-tailing the output, because tailing a
`.out.gz` costs a full decompress. That makes `--no-metrics` *slower* than a
warm full run on a gzipped corpus -- it is a cold-corpus optimization only. At
400k rows the parquet lands near 100 MB and reads back in under a second; pass
`columns=[...]` to `read_parquet` for analysis work, since materialising every
column costs a few hundred MB of pandas memory.

### 4. Analysis & Parsing

Parsing ORCA outputs, extracting energies, gradients, timings, populations:

- `oact_utilities/utils/analysis.py` - Comprehensive ORCA output parsers
  - `parse_max_forces()` - Extract max gradient from output
  - `parse_scf_steps()` - Count SCF iterations (pattern: `SCF CONVERGED AFTER X CYCLES`)
  - `parse_final_energy()` - Extract final energy
  - `get_engrad()` - Parse `.engrad` file (includes max force computation)
  - `parse_job_metrics()` - All-in-one with gzip support for quacc
  - `find_timings_and_cores()` - Extract wall time and core count
  - `parse_mulliken_population()` - Mulliken and Loewdin charges/spin populations
  - `validate_charge_spin_conservation()` - Verify electronic property consistency
  - `_validate_file_path()` - Security: prevent path traversal attacks

**Supported formats:**

- Regular ORCA text output
- Gzipped quacc output (`.out.gz`, `.engrad.gz`)
- ORCA `.engrad` binary format
- Sella optimization logs

### 5. Debugging Job Failures

Check these locations for common issues:

- ORCA `.out` files for calculation errors
- `sella.log` for optimization failures
- HPC scheduler output for resource issues
- Workflow database `error_message` column for tracked failures
- `fail_count` column to identify chronic failures
- `parse_failure_reason()` in `status.py` extracts failure reasons from ORCA output last lines (used by `clean.py` for marker files)

**Workflow debugging:**

```bash
# Show failed jobs with error messages
python -m oact_utilities.workflows.dashboard workflow.db --show-failed

# Show jobs that keep failing
python -m oact_utilities.workflows.dashboard workflow.db --show-chronic-failures 3

# Reset failed jobs to retry
python -m oact_utilities.workflows.dashboard workflow.db --reset-failed

# Reset with retry limit (skip chronic failures)
python -m oact_utilities.workflows.dashboard workflow.db --reset-failed --max-retries 3
```

### 6. New ORCA Recipes

Adding calculation types in `oact_utilities/core/orca/recipes.py`. Follow existing patterns like `single_point_calculation`, `ase_relaxation`, and `pure_ase_relaxation`. All recipes support the `mbis`, `nbo`, and `diis_option` parameters.

## Testing Patterns

Tests live in `tests/` with test data in `tests/files/`. When adding new functionality:

1. Add corresponding test in `tests/test_<module>.py`
2. Use fixtures for common test data
3. Mock ORCA calls for unit tests (actual ORCA not available in CI)
4. Use `Path(__file__).parent / "files"` for test data paths (no hardcoded paths)

**Test data:**

- `tests/files/orca_direct_example/` - Direct ORCA run outputs (AmO molecule)
- `tests/files/quacc_example/` - Quacc gzipped outputs (NpF3 molecule)
- Both used to test parsers against real ORCA output formats

**Current test modules:**

- `test_analysis.py` - Parser functions (forces, SCF, energy, Mulliken, metrics)
- `test_calculator.py` - ORCA calculator setup
- `test_hpc.py` - Job file generation
- `test_io.py` - I/O utilities
- `test_status.py` - Status checking and timeout detection
- `test_clean.py` - Job directory cleanup (patterns, purge, submit guard)
- `test_census.py` - DB-free corpus census (metal tiers, inp/engrad parsing, force stats, end-to-end)
- `test_fix_unlinked.py` - Fix unlinked jobs (auto-link, reset, status revalidation)
- `test_workflow.py` - Workflow DB operations
- `test_workflow_parsers.py` - Parsers with real ORCA data
- `test_submit_jobs.py` - Job submission
- `test_actinide_neighbors.py` - Actinide utilities
- `test_check_multi_spin.py` / `test_run_multi_spin.py` - Multi-spin workflows
- `test_chunk_architector.py` / `test_chunk_architector_lmdb.py` - CSV chunking
- `test_quacc.py` - Quacc integration
- `test_xtb_{calc,runner,submit}.py` - xTB engine. Mock layer runs everywhere; native tests are marked `xtb` (GFN2) or `gxtb` (g-xTB, `GXTB_PATH` only) and skip without a binary (`XTB_PATH`, `GXTB_PATH`). See docs/xtb_engine.md
- `test_preopt_{elements,gxtb,mlip,runner,submit,parsl,clean,db}.py` - Pre-optimization. Mock layer runs everywhere; native tests are marked `gxtb` / `mlip` and skip when the binary or model is absent (`GXTB_PATH`, `ORCA_PATH`, `OACT_TEST_CKPT`, `OACT_TEST_REGISTRY_MODEL`). See docs/preopt.md

## Performance Patterns

When working on database-heavy code or dashboard operations:

- **Exclude geometry column**: Use `include_geometry=False` or `_LIGHT_COLS` - geometry strings can be 58KB+ per row
- **SQL-level LIMIT**: Push `LIMIT` into SQL queries, never `fetchall()` then slice in Python
- **Batch commits**: On Lustre/GPFS, each `conn.commit()` forces a filesystem sync (~100-500ms). Batch multiple updates before committing
- **Parallel I/O**: Use `ThreadPoolExecutor` for scanning directories and extracting metrics (see dashboard.py)
- **Streaming reads**: Use `deque(f, maxlen=10)` to read only the last N lines instead of loading entire files
- **WAL mode + retry**: Database uses WAL mode with exponential backoff + jitter for concurrent Parsl access

See `docs/solutions/performance-issues/` for detailed writeups.

## Documentation Index

- `oact_utilities/workflows/README.md` - Comprehensive workflow documentation
- `oact_utilities/workflows/QUICKSTART.md` - 3-minute quick start guide
- `docs/parsl_integration.md` - Parsl mode architecture and usage
- `docs/preopt.md` - g-xTB / MLIP pre-optimization: flags, element coverage, files, DB columns, installing g-xTB, test strata
- `docs/xtb_engine.md` - xTB engine: flags, job directory files, `xtb_props.json` schema and units, DB columns, collector
- `docs/plans/` - Architecture decision records
- `docs/solutions/logic-errors/` - Documented bug fixes (SCF parsing, timeout priority)
- `docs/solutions/performance-issues/` - Performance optimization writeups
- `docs/solutions/architecture-patterns/` - Design patterns (omol_base, parallel metrics)
- `examples/wave2/MIGRATION_GUIDE.md` - Wave 2 workflow migration guide

## Important Notes

- The `data/` directory contains benchmark datasets and is excluded from the package
- Scripts in `oact_utilities/scripts/` often have hardcoded paths - these are working examples, not library code
- When modifying HPC utilities, test on both Flux (Tuolumne) and SLURM systems
- Parsl is an optional dependency - traditional mode works without it. Import is wrapped in try/except with `PARSL_AVAILABLE` flag
- SCF parsing: always use `SCF CONVERGED AFTER X CYCLES` pattern, NOT `SCF ITERATIONS` header
- Status checking: content-based checks MUST run before file-age timeout heuristic
- Spin format: CSV input already contains spin multiplicity (2S+1) - do NOT convert from unpaired electrons internally. `create_workflow_db` reads spin values as-is and validates via `validate_spin_multiplicity()`

## Agent Instructions

- Research the codebase before editing, and read a file before changing it. Make the code changes a request asks for; when a request is a question or an investigation, report the finding and the proposed fix instead of editing. Ask first before deleting files or job directories, running `clean` with `--execute`, writing to a workflow DB that is not a scratch copy, or committing and pushing: these are hard to undo or touch shared campaign data.
- Start replies with the substance and end when it is covered.
- Do not re-read files already read unless file may have changed.
- No em dashes, smart quotes, or decorative Unicode symbols.
- Plain hyphens and straight quotes only.
- User instructions always override this file.

###

    Coding

- Test your code before declaring done.
- Keep output concise.
- No inline prose. Use comments sparingly - only where logic is unclear.
- No abstractions for single-use operations.
- Three similar lines is better than a premature abstraction.
- No error handling for scenarios that cannot happen.
- Code output must be copy-paste safe.
- For a bug, state what it is, where (file:line), and the fix.
- Never speculate about a bug without reading the relevant code first.
- If bug cause is unclear: say so. Do not guess. We can iterate on finding the right cause.

###

    Analysis

- Reporting: Lead with the finding. Context and methodology after.
- Reporting: Open with a short summary of the main findings.
- Reporting: Supporting data second.
- Reporting: Caveats and limitations last.
- Formatting: Safe for copy-paste into spreadsheets and documents.
- Formatting: Tables use plain pipe characters.
- Formatting: Numbers must include units. Never ambiguous values.
- Distinguish clearly between what the data shows and what is inferred.
- Label inferences explicitly: "Based on the trend..." not stated as fact.
- Never fabricate data points, statistics, or citations.
- If confidence is low: state it explicitly with a reason.
