"""xTB engine job-directory shim, status detection and Parsl wrapper (fake xtb)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from oact_utilities.core.xtb.runner import (
    is_xtb_job_dir,
    run_xtb_in_job_dir,
    write_xtb_shim,
)
from oact_utilities.utils.status import check_job_termination, xtb_failure
from oact_utilities.workflows.submit_jobs import prepare_job_directory

REPO = Path(__file__).resolve().parents[1]
WATER = "3\n\nO 0 0 0.12\nH 0 0.76 -0.48\nH 0 -0.76 -0.48\n"
needs_parsl = pytest.mark.skipif(
    importlib.util.find_spec("parsl") is None, reason="parsl not installed"
)


def _status(job: Path) -> dict:
    return json.loads((job / "xtb_status.json").read_text())


def test_shim_subprocess_writes_props_and_status(fake_xtb: str, tmp_path: Path) -> None:
    write_xtb_shim(
        tmp_path, WATER, 1, 1, xtb_path=fake_xtb, threads=3, grad=True, job_id=9
    )
    assert is_xtb_job_dir(tmp_path)
    env = os.environ | {"OACT_UTILITIES_REPO_ROOT": str(REPO)}
    proc = subprocess.run(
        [sys.executable, "run_xtb.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    status = _status(tmp_path)
    assert status["ok"] and status["error"] == "" and status["job_id"] == 9
    props = json.loads((tmp_path / "xtb_props.json").read_text())
    assert (
        props["schema_version"] == 1 and props["natoms"] == 3 and props["threads"] == 3
    )
    assert props["charge"] == 1 and sum(props["charges_e"]) == pytest.approx(1.0)
    assert props["dipole_check_au"] < 1e-10
    assert len(props["gradient_eh_bohr"]) == 3
    # Raw xtb files stay out of the job directory root (the generic scan reads *out there).
    assert (
        not list(tmp_path.glob("*.out")) and (tmp_path / "xtb_run" / "xtb.out").exists()
    )
    assert (
        check_job_termination(str(tmp_path)) == 1 and xtb_failure(str(tmp_path)) is None
    )


def test_gxtb_shim_runs_an_actinide(fake_xtb: str, tmp_path: Path) -> None:
    uf = "2\n\nU 0 0 0\nF 0 0 2.02\n"
    write_xtb_shim(tmp_path, uf, 0, 4, method="gxtb", xtb_path=fake_xtb, grad=True)
    config = json.loads((tmp_path / "xtb_config.json").read_text())
    assert run_xtb_in_job_dir(tmp_path, **config) == 0
    props = json.loads((tmp_path / "xtb_props.json").read_text())
    assert props["method"] == "gxtb" and props["symbols"] == ["U", "F"]
    assert len(props["atomic_quadrupoles_au"]) == 2 and props["dipole_check_au"] < 1e-6
    assert len(props["gradient_eh_bohr"]) == 2
    assert _status(tmp_path)["ok"] and check_job_termination(str(tmp_path)) == 1


def test_gxtb_dipole_check_violation_fails_the_job(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_DIPOLE_ERROR", "0.01")
    write_xtb_shim(tmp_path, WATER, 0, 1, method="gxtb", xtb_path=fake_xtb)
    assert run_xtb_in_job_dir(tmp_path, 0, 1, method="gxtb", xtb_path=fake_xtb) == 1
    assert "dipole check" in _status(tmp_path)["error"]
    assert (tmp_path / "xtb_props.json").exists()


def test_failure_is_recorded_and_graded_failed(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_MODE", "xtb_error")
    write_xtb_shim(tmp_path, WATER, 0, 1, xtb_path=fake_xtb)
    assert run_xtb_in_job_dir(tmp_path, 0, 1, xtb_path=fake_xtb) == 1
    assert "fake root cause" in _status(tmp_path)["error"]
    assert not (tmp_path / "xtb_props.json").exists()
    assert check_job_termination(str(tmp_path)) == -1
    assert "fake root cause" in xtb_failure(str(tmp_path))


def test_dipole_check_violation_fails_the_job(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_DIPOLE_ERROR", "0.01")
    write_xtb_shim(tmp_path, WATER, 0, 1, xtb_path=fake_xtb)
    assert run_xtb_in_job_dir(tmp_path, 0, 1, xtb_path=fake_xtb) == 1
    assert "dipole check" in _status(tmp_path)["error"]
    assert (tmp_path / "xtb_props.json").exists()  # kept for inspection


def test_dipole_residual_within_size_scaled_limit_passes(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SCF-level noise between xtb's printed charges and dipole: above the old fixed 1e-4
    # e*Bohr limit, below the limit for a structure of this extent.
    monkeypatch.setenv("FAKE_XTB_DIPOLE_ERROR", "0.0002")
    write_xtb_shim(tmp_path, WATER, 0, 1, xtb_path=fake_xtb)
    assert run_xtb_in_job_dir(tmp_path, 0, 1, xtb_path=fake_xtb) == 0
    props = json.loads((tmp_path / "xtb_props.json").read_text())
    assert 1e-4 < props["dipole_check_au"] < props["dipole_check_limit_au"] < 1e-3


def test_rerun_drops_stale_results(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_xtb_shim(tmp_path, WATER, 0, 1, xtb_path=fake_xtb)
    assert run_xtb_in_job_dir(tmp_path, 0, 1, xtb_path=fake_xtb) == 0
    monkeypatch.setenv("FAKE_XTB_MODE", "bad_exit")
    assert run_xtb_in_job_dir(tmp_path, 0, 1, xtb_path=fake_xtb) == 1
    assert not (tmp_path / "xtb_props.json").exists()
    assert check_job_termination(str(tmp_path)) == -1


def test_status_without_result_is_running_then_timeout(tmp_path: Path) -> None:
    write_xtb_shim(tmp_path, WATER, 0, 1)
    assert check_job_termination(str(tmp_path)) == 0
    old = time.time() - 10 * 3600
    os.utime(tmp_path, (old, old))
    assert check_job_termination(str(tmp_path), hours_cutoff=6) == -2
    # The marker wins over an ORCA-looking file in the same directory.
    (tmp_path / "stray.out").write_text("****ORCA TERMINATED NORMALLY****\n")
    assert check_job_termination(str(tmp_path), hours_cutoff=1e6) == 0


def _record() -> MagicMock:
    rec = MagicMock()
    rec.id, rec.orig_index, rec.job_dir = 1, 42, None
    rec.geometry = "O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48"
    rec.charge, rec.spin = 0, 1
    return rec


def _wrapper(job: Path, cfg: dict) -> dict:
    from oact_utilities.workflows.submit_jobs import orca_job_wrapper

    return orca_job_wrapper.func(1, str(job), cfg, timeout_seconds=60)


@needs_parsl
def test_parsl_wrapper_completes_without_orca(fake_xtb: str, tmp_path: Path) -> None:
    cfg = {"engine": "xtb", "xtb_path": fake_xtb}
    job = prepare_job_directory(
        _record(), tmp_path / "jobs", orca_config=cfg, n_cores=1
    )
    result = _wrapper(job, cfg)
    assert result["status"] == "completed", result
    assert (job / "xtb_props.json").exists() and (job / "xtb_driver.log").exists()
    assert not (job / "orca.inp").exists() and not list(job.glob("orca_tmp_*"))


@needs_parsl
def test_parsl_wrapper_reports_xtb_error(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_MODE", "xtb_error")
    cfg = {"engine": "xtb", "xtb_path": fake_xtb}
    job = prepare_job_directory(
        _record(), tmp_path / "jobs", orca_config=cfg, n_cores=1
    )
    result = _wrapper(job, cfg)
    assert result["status"] == "failed"
    assert result["error"].startswith("xTB failed: RuntimeError: xtb: fake root cause")


@needs_parsl
def test_parsl_wrapper_missing_shim(tmp_path: Path) -> None:
    result = _wrapper(tmp_path, {"engine": "xtb"})
    assert result["status"] == "failed" and "xTB script not found" in result["error"]
