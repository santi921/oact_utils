# xTB engine (GFN2-xTB and g-xTB single points)

`--engine xtb` runs one xtb single point per structure in place of ORCA, through the same workflow database, Parsl
launchers, status tracking and dashboard. Each job leaves Mulliken charges and cumulative atomic dipoles and
quadrupoles in `xtb_props.json`. Default is `--engine orca`; nothing changes unless the flag is passed.

Two methods run through the same path:

| `--xtb-method` | Method | Elements | Per-atom data read from |
| -------------- | ------ | -------- | ----------------------- |
| `gfn2` (default) | GFN2-xTB | Z = 1-86 (H to Rn) without the lanthanides (Z = 57-71) | `xtbout.json` (`xtb --json`), full double precision |
| `gxtb` | g-xTB | Z = 1-103 (H to Lr, actinides included) | `charges` file and the tables in `xtb.out` |

Scope: single points, Parsl mode only. See "Not yet supported" below.

## Quick start

```bash
# 1. One database per engine. Build it from the same source as the DFT database so orig_index matches.
python -m oact_utilities.workflows.submit_jobs evals_xtb.db jobs_xtb/ \
    --use-parsl --engine xtb --xtb-path /path/to/xtb \
    --max-workers 32 --cores-per-worker 1

# 2. Collect per-atom properties into one table (one row per atom)
python oact_utilities/scripts/collect_xtb_props.py evals_xtb.db jobs_xtb/ -o xtb_props.parquet

# Actinides: g-xTB instead of GFN2 (its own database and job root)
python -m oact_utilities.workflows.submit_jobs evals_gxtb.db jobs_gxtb/ \
    --use-parsl --engine xtb --xtb-method gxtb --xtb-path /path/to/gxtb-build/bin/xtb \
    --max-workers 32 --cores-per-worker 1
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--engine {orca,xtb}` | orca | Calculation engine |
| `--xtb-method {gfn2,gxtb}` | gfn2 | xTB Hamiltonian (table above) |
| `--xtb-path PATH` | `--gxtb-path`, then `xtb` on PATH | xtb executable |
| `--xtb-grad` | off | Also compute the gradient (stored in `xtb_props.json`, and `force_max` in the DB) |
| `--scf-maxiter N` | 250 | SCF iteration cap passed to xtb (`--iterations`) |
| `--skip-unsupported` | off | Skip rows with elements the method does not cover instead of aborting the submit |

`--engine xtb` is rejected together with `--optimizer`, `--preopt`, `--nbo`, `--mbis`, `--mem-per-job`, a
`--simple-input` other than the default, or without `--use-parsl`. `--orca-path` is not needed.

The same keys exist in `OrcaConfig` (`engine`, `xtb_method`, `xtb_path`, `xtb_grad`) for programmatic use.

## Rules

- **One database per engine.** A row has one status, so ORCA and xTB cannot share a database. Build two databases
  from the same source and join results on `orig_index`. Nothing stops `submit_jobs` without `--engine xtb` from
  launching DFT on an xTB database: keep the flag in the launch script.
- **A GFN2 single point takes well under a second.** Parsl task overhead dominates, so use `--cores-per-worker 1`
  and as many workers as the node has cores. This is fine up to a few thousand structures; corpus scale needs
  chunked tasks, which do not exist yet.
- **One database per method too.** GFN2 and g-xTB results for the same structures go in separate databases.
- **One binary runs both methods.** The g-xTB build of xtb (6.7.1, grimme-lab/g-xtb release v2.0.1) runs plain
  GFN2 with `--gfn 2` and g-xTB with `--gxtb`. A stock xtb has no `--gxtb`, so `--xtb-method gxtb` needs the g-xTB
  build; see docs/preopt.md for installing it.
- **A g-xTB single point takes about 1 s** for a 40 to 150 atom actinide complex on one core (measured on a laptop).

## Unsupported elements and wrong spin labels

Both are refused, never run silently:

- **Elements outside the method.** The submit reads the `elements` column of every row. If any row has an element
  the method does not cover, it prints the count per element and stops before anything is submitted (with GFN2 and
  actinides it also points to `--xtb-method gxtb`). With `--skip-unsupported` those rows are left out and stay
  `to_run`; they are not marked failed. The worker checks the actual geometry again, so a row whose `elements`
  column is empty or wrong becomes a failed job with `GFN2-xTB does not support element(s) ...` instead of running.
- **Lanthanides with GFN2.** GFN2-xTB has lanthanide parameters but keeps the 4f electrons in the core, so the
  multiplicity of a DFT row does not describe its valence space. Measured: EuCl3 at multiplicity 7 exits 0 with
  -0.79 e on Eu and passes the dipole and spin checks (closed shell: +0.84 e; g-xTB: +1.75 e), and CeCl3 at
  multiplicity 2 is refused by xtb. Lanthanides are therefore outside the GFN2 coverage here; run them with
  `--xtb-method gxtb`, which treats the f electrons explicitly.
- **Charge and multiplicity that do not fit the electron count.** With `--uhf`, xtb itself stops (`Total number
  of electrons ... and number unpaired electrons ... is not compatible`). Without `--uhf` (multiplicity 1) xtb
  picks the spin state on its own: an odd-electron structure labelled as a singlet runs as a doublet and exits 0.
  The parser compares the number of unpaired electrons xtb reports with `mult - 1` and fails the job when they
  differ.

## How it runs

1. `prepare_job_directory()` writes `input.xyz`, `xtb_config.json` and the static shim `run_xtb.py`. No ORCA input
   is written and no value is interpolated into code. `run_xtb.py` is also the marker that identifies an xTB job
   directory to the status checks.
2. The Parsl wrapper runs `python run_xtb.py` and grades the job from `xtb_status.json`.
3. The shim runs, inside `xtb_run/`:

   ```
   xtb in.xyz --gfn 2 --chrg Q --iterations N [--uhf M-1] --json [--grad]                  # gfn2
   xtb in.xyz --gxtb  --chrg Q --iterations N [--uhf M-1] --verbose --quadrupole [--grad]  # gxtb
   ```

   `--uhf` is passed only for multiplicity above 1 (any `--uhf`, even 0, forces an unrestricted run). `xtb_run/`
   is cleared first, because xtb restarts from any `xtbrestart` it finds.
4. If the SCF does not converge, the guess is seeded from an SCF at 3000 K electronic temperature and the single
   point is rerun at the default temperature from that density (the same fallback the pre-optimizer uses).
   `xtb_status.json` records it in `detail`.

The SCF runs at xtb's default accuracy (no `--acc`) and the default cap of 250 cycles; see "SCF convergence on
actinide complexes" below for why a tighter setting was dropped.

g-xTB has no JSON output (`xtb --gxtb --json` writes no `xtbout.json`), so its results are read from text:
charges from the `charges` file (8 decimals), atomic dipoles (6 decimals) and atomic quadrupoles (4 decimals) from
the tables that `--verbose --quadrupole` adds to `xtb.out`. The stored values carry that precision.

Files in the job directory:

| File | Content |
| ---- | ------- |
| `input.xyz` | Geometry xtb ran on (Angstrom) |
| `xtb_config.json`, `run_xtb.py` | Shim parameters and the shim (also the xTB marker) |
| `xtb_props.json` | Normalized results, schema below. The source of truth for per-atom data |
| `xtb_status.json` | `ok`, `error`, `detail`, `seconds`, `method`, `xtb_version`, `job_id` |
| `xtb_driver.log`, `xtb_driver.err` | Shim stdout and stderr |
| `xtb_run/` | Raw xtb files: `in.xyz`, `xtb.out`, `xtb.err`, `xtbout.json` (GFN2 only), `charges`, `wbo`, `xtbrestart` |

Raw xtb files stay inside `xtb_run/` on purpose: the generic completion scan reads any file in the job directory
whose name ends in `out`, so an `xtb.out` at the top level would be graded as an ORCA output.

## `xtb_props.json` (schema version 1)

| Key | Shape | Unit | Content |
| --- | ----- | ---- | ------- |
| `schema_version` | scalar | - | 1 |
| `method`, `xtb_version`, `flags` | - | - | Provenance |
| `charge`, `mult`, `natoms`, `symbols` | - | - | Input |
| `energy_eh` | scalar | Hartree | Total energy |
| `homo_lumo_gap_ev` | scalar | eV | HOMO-LUMO gap |
| `charges_e` | [N] | e | Mulliken charges |
| `atomic_dipoles_au` | [N][3] | e\*Bohr | Cumulative atomic dipoles |
| `atomic_quadrupoles_au` | [N][6] | e\*Bohr^2 | Traceless cumulative atomic quadrupoles |
| `quadrupole_order` | [6] | - | `xx, xy, yy, xz, yz, zz` |
| `molecular_dipole_au` | [3] | e\*Bohr | Molecular dipole (GFN2: xtb's "full" row; g-xTB: the "total" row) |
| `dipole_check_au` | scalar | e\*Bohr | Largest component of `sum_i(q_i r_i + mu_i) - molecular dipole` |
| `dipole_check_limit_au` | scalar | e\*Bohr | Size-scaled limit for `dipole_check_au`; the job is failed above it |
| `gradient_eh_bohr` | [N][3] or null | Eh/Bohr | Only with `--xtb-grad` |
| `seconds`, `threads` | scalar | s, - | Wall time of the job, OMP threads |

The dipole check is computed for every job and stored, so each result carries its own evidence that the sign and
unit conventions were read correctly. A job whose check exceeds `dipole_check_limit_au` is marked failed (its
`xtb_props.json` is kept for inspection).

The limit scales with the size of the structure: `1e-4 e * sum_i|r_i - centroid|` (absolute Cartesian components,
Bohr, at least 1 Bohr). A fixed limit does not work, because xtb's printed charges and its printed dipole agree
only to the SCF convergence, and a charge difference of `dq` per atom moves the sum by up to
`dq * sum_i|r_i - centroid|`. Measured with GFN2 at default accuracy on 83 complexes of 49 to 145 atoms:

| Reading | Difference per Bohr of `sum_i|r_i - centroid|` (e), median | min | max |
| ------- | ---------------------------------------------------------- | --- | --- |
| Correct | 1.1e-6 | 9.6e-9 | 1.2e-5 |
| Atomic dipoles omitted | 5.6e-4 | 1.8e-5 | 4.5e-3 |
| Atomic dipole sign flipped | 1.1e-3 | 3.6e-5 | 9.0e-3 |
| Coordinates read in Angstrom | 8.7e-4 | 5.0e-5 | 8.7e-3 |

In absolute terms the correct reading differs by up to 1.5e-2 e\*Bohr on those structures (78 of 83 above 1e-4),
while energies and charges agree with a tightly converged run to 2e-4 mEh and 2.4e-5 e. The check therefore
guards against a systematic misread (which fails nearly every job), not every single structure: one with no
dipole passes any reading. With g-xTB the difference stays below 8e-6 e\*Bohr, limited by the printed decimals.

Conventions were verified against xtb 6.7.1 on water, H3O+ and the OH radical: `sum(q_i r_i)` reproduces xtb's
"q only" dipole row, adding the atomic dipoles reproduces the "full" row, and the molecular traceless quadrupole
rebuilt from charges, atomic dipoles and atomic quadrupoles in the order above reproduces all three printed rows
("q only", "q+dip", "full") to the three printed decimals.

g-xTB uses the same quantities, units and component order. Checked on H2O, H3O+, OH, OH-, UF, UO2(2+) and UO2FCl:

- the dipole sum matches the printed total to 2e-6 e\*Bohr (4e-6 on the 43 to 145 atom actinide complexes);
- atomic quadrupoles are traceless to the printed precision and do not change when the molecule is translated;
- for a rotated molecule the atomic dipoles equal the rotated vectors to 1e-6 and the atomic quadrupoles equal
  `R theta R^T` to 1e-4, which rules out a different scaling of the off-diagonal components.

The "total" row of the g-xTB quadrupole table is not stored. Its diagonal matches the molecular traceless
quadrupole rebuilt from the per-atom values, but its off-diagonal components carry twice the charge and dipole
contribution and do not rotate as a tensor, so it is not a usable molecular quadrupole. Rebuild it from the
per-atom values if needed.

## SCF convergence on actinide complexes

Measured on 211 structures (196 actinide complexes of 4 to 145 atoms plus small test molecules) with g-xTB.

- **Default accuracy is the setting that finishes.** With `--acc 0.01` and 250 cycles, 51 of 211 jobs ended
  with "SCF not converged", mostly Bk, Cf, Es and Fm (36 to 44% of each). Rerunning those 51:

  | Setting | Converged (of 51) | Direct | Via seeding fallback |
  | ------- | ----------------- | ------ | -------------------- |
  | `--acc 0.01`, 250 cycles | 2 | 0 | 2 |
  | `--acc 0.01`, 1000 cycles | 37 | 28 | 9 |
  | default accuracy, 250 cycles | 48 | 41 | 7 |
  | default accuracy, 1000 cycles | 49 | 47 | 2 |

- **The default is looser on those hard cases.** Across the 37 structures that converged at both default/1000
  and tight/1000, the tight energy is lower in 36 (median 1.0 mEh, up to 60 mEh) and the largest per-atom charge
  difference has a median of 0.007 e (above 0.01 e in 14, up to 0.34 e). Treat g-xTB charges on open-shell late
  actinides as carrying that uncertainty.
- **The SCF solution is not unique.** One Cf complex converged directly on macOS and through the seeding
  fallback on Perlmutter (different builds of xtb 6.7.1): 19 mEh apart, gaps of 3.34 and 2.39 eV, charges
  differing by up to 0.11 e. `xtb_status.json` records the fallback in `detail`.
- **With the current defaults** (local rerun of all 211): 207 completed, 3 failed SCF, 1 failed on a deliberately
  impossible multiplicity; 8 went through the seeding fallback; the dipole check stayed below 0.2% of its limit.
  The same defaults with GFN2 on 84 non-actinide complexes of 49 to 145 atoms: 83 completed, 1 failed SCF, and the
  dipole check stayed below 12% of its limit.
- `--scf-maxiter N` raises the cycle cap. `run_xtb_singlepoint(accuracy=...)` still accepts a tighter setting.

## Status and database

- `check_job_termination()` detects an xTB directory by `run_xtb.py` before any other check: `xtb_status.json`
  with `ok` gives completed, with an error gives failed, absent gives running, or timeout once the directory is
  older than the cutoff. `dashboard --update` therefore agrees with the Parsl run.
- A failure stores xtb's own message in `error_message`, for example
  `xTB failed: RuntimeError: xtb: Assigned number of unpaired electrons ... is not consistent with the total number of electrons`.
- `--reset-failed` followed by a resubmit reruns the job. The earlier attempt (`xtb_status.json`,
  `xtb_props.json`, `xtb_run/`) moves to `failed_attempt_<N>/`, so a rerun is never graded by the old status file.
- Rows with elements the method does not cover abort the submit, or are skipped with `--skip-unsupported`. They
  stay `to_run` and are never marked failed. The worker checks again before running (section above).

Database columns:

| Column | Value for an xTB job |
| ------ | -------------------- |
| `engine` | `xtb` (NULL means ORCA). Added to existing databases on open |
| `final_energy` | GFN2-xTB or g-xTB total energy (Hartree). Not comparable with DFT energies or with each other |
| `wall_time`, `n_cores` | Job wall time (s) and OMP threads |
| `force_max` | Largest per-atom gradient norm (Eh/Bohr), only with `--xtb-grad` |
| `n_basis` | Still derived at insert for the ORCA default basis; meaningless here |

No per-atom data goes into the database. `scf_steps`, `max_forces`, the quality scalars and `generator_data` stay
NULL, so `dashboard --show-quality` has nothing to show for an xTB database.

Dashboard and cleanup on an xTB database:

- `--show-metrics` and the W&B snapshot include xTB rows (energy, wall time, cores) and leave out the forces
  block, which needs `max_forces`.
- `--update --extract-metrics` treats an xTB row with a `final_energy` as extracted, so each run only reads the
  rows that are new.
- `clean --purge-failed` (and `--purge-on-fail`) writes xtb's error from `xtb_status.json` into the
  `.do_not_rerun.json` marker, so `error_message` keeps the reason after the purge.

## Collector

`collect_xtb_props.py <db> <root> -o out.parquet` (or `.csv`) writes one row per atom of every completed job:
`orig_index`, `job_id`, `atom_index`, `symbol`, `z`, `charge_e`, `dipole_{x,y,z}_au`,
`quadrupole_{xx,xy,yy,xz,yz,zz}_au`, plus per-structure `natoms`, `charge`, `mult`, `energy_eh`,
`homo_lumo_gap_ev`, `dipole_check_au`, `dipole_check_limit_au`, `method`, `xtb_version`. Completed rows without a readable
`xtb_props.json` are reported and left out. `--reroot` resolves each job as `<root>/<basename>` for a corpus that
moved.

## Not yet supported

- **Full-precision g-xTB multipoles.** The text tables give 6 decimals for dipoles and 4 for quadrupoles; more
  needs JSON output from a later g-xTB release.
- **Traditional mode.** The per-job batch-script writers (Flux, SLURM, Sandia, DRAC) do not run xtb.
- **Geometry optimization** with xtb as the engine.
- **Census** has no xTB branch; `clean.py` keeps the xTB result files and has no rule for `xtb_run/`.
- **Chunked Parsl tasks** for corpus-scale runs.
- **Local Parsl on macOS.** The htex workers call `os.sched_getaffinity`, which macOS lacks, so no task ever
  starts (ORCA or xTB). Run the launchers on Linux; the tests call the wrapper function directly.

## Tests

| Layer | Marker | Needs | CI |
| ----- | ------ | ----- | -- |
| Mock | none | Fake xtb in `tests/conftest.py`: a self-consistent `xtbout.json`, or the g-xTB `charges` file and text tables | yes |
| Parsl wrapper | none | `orca_job_wrapper.func` with the fake xtb and the real shim | yes |
| Native GFN2 | `xtb` | A real xtb from `XTB_PATH`, `GXTB_PATH` or PATH | skipped |
| Native g-xTB | `gxtb` | The g-xTB build from `GXTB_PATH` | skipped |

Files: `tests/test_xtb_calc.py` (flags, SCF fallback, both parsers, dipole check, spin guard, native conventions
including the g-xTB rotation test on a uranyl halide),
`tests/test_xtb_runner.py` (shim, status, Parsl wrapper), `tests/test_xtb_submit.py` (job prep, element filter,
CLI validation, DB column, dashboard metrics, collector).

```bash
XTB_PATH=/path/to/xtb GXTB_PATH=/path/to/gxtb-build/bin/xtb pytest tests/test_xtb_*.py
```
