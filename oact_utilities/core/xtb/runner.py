"""Run an xTB single point inside a job directory (``--engine xtb``).

``prepare_job_directory`` writes ``input.xyz``, ``xtb_config.json`` and the static shim
``run_xtb.py`` (``write_xtb_shim``). ``run_xtb.py`` is also the marker that identifies an xTB job
directory to the status checks. On the compute worker ``python run_xtb.py`` runs xtb inside
``xtb_run/`` and writes ``xtb_props.json`` then ``xtb_status.json``.

Raw xtb files stay inside ``xtb_run/``: the generic completion scan reads any file in the job
directory whose name ends in ``out``, so an ``xtb.out`` at the top level would be graded as an
ORCA output.

Exit code is 0 on success, 1 on failure.
"""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path
from typing import Any

from oact_utilities.core.preopt.elements import UnsupportedElementsError
from oact_utilities.core.preopt.gxtb import read_engrad, xtb_version
from oact_utilities.core.xtb.calc import XTBOUT_JSON, run_xtb_singlepoint
from oact_utilities.core.xtb.parse import (
    PROPS_FILE,
    read_gxtb_output,
    read_xtbout_json,
)

CONFIG_FILE = "xtb_config.json"
INPUT_XYZ = "input.xyz"
SHIM_FILE = "run_xtb.py"
STATUS_FILE = "xtb_status.json"
WORKDIR = "xtb_run"
DRIVER_LOG = "xtb_driver.log"


def is_xtb_job_dir(job_dir: str | Path) -> bool:
    """True when ``job_dir`` was prepared for the xTB engine (holds ``run_xtb.py``)."""
    return (Path(job_dir) / SHIM_FILE).is_file()


def run_xtb_in_job_dir(
    job_dir: str | Path,
    charge: int,
    mult: int,
    method: str = "gfn2",
    xtb_path: str = "xtb",
    threads: int = 1,
    scf_iterations: int = 250,
    grad: bool = False,
    job_id: str | int | None = None,
) -> int:
    """Run xtb on ``input.xyz`` in ``job_dir``; return the process exit code (see module doc)."""
    job = Path(job_dir)
    # A stale result from an earlier attempt must not read as this run's outcome.
    (job / STATUS_FILE).unlink(missing_ok=True)
    (job / PROPS_FILE).unlink(missing_ok=True)
    t0 = time.time()
    status: dict[str, Any] = {
        "ok": False,
        "error": "",
        "detail": "",
        "seconds": None,
        "method": method,
        "xtb_version": "",
        "job_id": job_id,
    }
    try:
        xyz = (job / INPUT_XYZ).read_text()
        run = run_xtb_singlepoint(
            xyz,
            charge,
            mult,
            job / WORKDIR,
            xtb_path=xtb_path,
            method=method,
            threads=threads,
            scf_iterations=scf_iterations,
            grad=grad,
        )
        status["detail"] = run.detail
        gradient = read_engrad(run.workdir / "in.engrad")[1] if grad else None
        if method == "gxtb":
            props = read_gxtb_output(
                run.workdir, xyz, charge, mult, run.flags, gradient
            )
        else:
            props = read_xtbout_json(
                run.workdir / XTBOUT_JSON,
                xyz,
                charge,
                mult,
                method,
                run.flags,
                gradient,
            )
        props.seconds = time.time() - t0
        props.threads = threads
        props.write(job)
        status["xtb_version"] = props.xtb_version or run.xtb_version
        if props.dipole_check_au > props.dipole_check_limit_au:
            raise ValueError(
                f"dipole check {props.dipole_check_au:.2e} e*Bohr exceeds the limit "
                f"{props.dipole_check_limit_au:.2e} for this structure: multipole "
                "conventions not as expected"
            )
        status["ok"] = True
    except Exception as exc:  # noqa: BLE001 -- every failure must reach xtb_status.json
        status["error"] = f"{type(exc).__name__}: {exc}"[:500]
        if isinstance(exc, UnsupportedElementsError):
            status["detail"] = "unsupported_elements"
    if not status["xtb_version"]:
        status["xtb_version"] = xtb_version(xtb_path)
    status["seconds"] = time.time() - t0
    (job / STATUS_FILE).write_text(json.dumps(status, indent=2) + "\n")
    print(f"[xtb] {method} ok={status['ok']} error={status['error']!r}")
    return 0 if status["ok"] else 1


def write_xtb_shim(
    outputdir: str | Path,
    xyz: str,
    charge: int,
    mult: int,
    method: str = "gfn2",
    xtb_path: str = "xtb",
    threads: int = 1,
    scf_iterations: int = 250,
    grad: bool = False,
    job_id: str | int | None = None,
) -> Path:
    """Write ``input.xyz``, ``xtb_config.json`` and the static ``run_xtb.py`` shim.

    The shim reads the JSON and calls ``run_xtb_in_job_dir``; no value is interpolated into
    code. Returns the path to the shim.
    """
    outputdir = Path(outputdir)
    (outputdir / INPUT_XYZ).write_text(xyz)
    config: dict[str, Any] = {
        "charge": charge,
        "mult": mult,
        "method": method,
        "xtb_path": xtb_path,
        "threads": threads,
        "scf_iterations": scf_iterations,
        "grad": grad,
        "job_id": job_id,
    }
    (outputdir / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n")
    shim = outputdir / SHIM_FILE
    shim.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python
            \"\"\"Generated xTB single-point runner. Reads xtb_config.json.\"\"\"
            import json
            import os
            import sys
            from pathlib import Path

            repo_root = os.environ.get("OACT_UTILITIES_REPO_ROOT")
            if repo_root:
                sys.path.insert(0, repo_root)

            from oact_utilities.core.xtb.runner import run_xtb_in_job_dir

            config = json.loads(Path("xtb_config.json").read_text())
            sys.exit(run_xtb_in_job_dir(job_dir=".", **config))
            """
        )
    )
    shim.chmod(0o700)
    return shim
