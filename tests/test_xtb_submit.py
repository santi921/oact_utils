"""xTB engine wiring: job preparation, element filter, CLI validation, DB column, collector."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from oact_utilities.core.preopt.elements import (
    UnsupportedElementsError,
    gfn2_supported_elements,
)
from oact_utilities.core.xtb.runner import run_xtb_in_job_dir
from oact_utilities.scripts.collect_xtb_props import collect
from oact_utilities.utils.architector import create_workflow_db
from oact_utilities.utils.status import check_job_termination
from oact_utilities.workflows import submit_jobs
from oact_utilities.workflows.architector_workflow import (
    _METRIC_COLUMNS,
    ArchitectorWorkflow,
    JobStatus,
)
from oact_utilities.workflows.clean import _extract_failure_info
from oact_utilities.workflows.dashboard import (
    _extract_metrics_from_dir,
    backfill_metrics,
    print_metrics_summary,
)
from oact_utilities.workflows.submit_jobs import (
    _archive_previous_attempt,
    filter_unsupported_preopt_elements,
    prepare_job_directory,
    submit_batch,
)
from oact_utilities.workflows.wandb_logger import compute_metrics_stats

CFG = {"engine": "xtb", "xtb_path": "/fake/xtb"}


def _record(elements: str = "O;H;H", spin: int = 1, charge: int = 0) -> MagicMock:
    rec = MagicMock()
    rec.id, rec.orig_index, rec.job_dir = 1, 42, None
    rec.geometry = "O 0.0 0.0 0.12\nH 0.0 0.76 -0.48\nH 0.0 -0.76 -0.48"
    rec.charge, rec.spin, rec.elements = charge, spin, elements
    return rec


def test_prepare_writes_xtb_inputs_and_no_orca_input(tmp_path: Path) -> None:
    job = prepare_job_directory(
        _record(spin=2, charge=-1),
        tmp_path,
        orca_config={**CFG, "scf_MaxIter": 400, "xtb_grad": True},
        n_cores=3,
    )
    assert (job / "run_xtb.py").exists() and (job / "input.xyz").exists()
    assert not (job / "orca.inp").exists()
    assert json.loads((job / "xtb_config.json").read_text()) == {
        "charge": -1,
        "mult": 2,
        "method": "gfn2",
        "xtb_path": "/fake/xtb",
        "threads": 3,
        "scf_iterations": 400,
        "grad": True,
        "job_id": 1,
    }


def test_default_engine_writes_orca_input_and_no_xtb_files(tmp_path: Path) -> None:
    job = prepare_job_directory(
        _record(), tmp_path, orca_config={"orca_path": "/f/orca"}
    )
    assert (job / "orca.inp").exists()
    assert not (job / "run_xtb.py").exists() and not (job / "xtb_config.json").exists()


@pytest.mark.parametrize("key", ["optimizer", "preopt", "nbo", "mbis"])
def test_prepare_rejects_orca_only_options(tmp_path: Path, key: str) -> None:
    value = {"optimizer": "sella", "preopt": "gxtb"}.get(key, True)
    with pytest.raises(ValueError, match=f"single points only; unset {key}"):
        prepare_job_directory(_record(), tmp_path, orca_config={**CFG, key: value})


def test_reprepare_and_archive_clear_previous_attempt(
    fake_xtb: str, tmp_path: Path
) -> None:
    cfg = {"engine": "xtb", "xtb_path": fake_xtb}
    job = prepare_job_directory(_record(), tmp_path, orca_config=cfg)
    assert run_xtb_in_job_dir(job, 0, 1, xtb_path=fake_xtb) == 0
    assert check_job_termination(str(job)) == 1
    _archive_previous_attempt(job)
    archived = {p.name for p in (job / "failed_attempt_1").iterdir()}
    assert {"xtb_status.json", "xtb_props.json", "xtb_run"} <= archived
    assert check_job_termination(str(job)) == 0
    (job / "xtb_status.json").write_text('{"ok": false, "error": "old"}')
    prepare_job_directory(_record(), tmp_path, orca_config=cfg)
    assert not (job / "xtb_status.json").exists()


def test_orca_prepare_drops_xtb_marker(tmp_path: Path) -> None:
    job = prepare_job_directory(_record(), tmp_path, orca_config=CFG)
    prepare_job_directory(_record(), tmp_path, orca_config={"orca_path": "/f/orca"})
    assert not (job / "run_xtb.py").exists()


def test_gfn2_coverage_stops_at_radon_and_skips_lanthanides() -> None:
    supported = gfn2_supported_elements()
    assert {"H", "I", "Ba", "Hf", "Rn"} <= supported and len(supported) == 71
    assert not {"Fr", "U"} & supported
    # 4f in core: the DFT multiplicity does not apply, so lanthanides go to g-xTB.
    assert not {"La", "Ce", "Eu", "Lu"} & supported


def test_filter_aborts_then_skips_unsupported(capsys: pytest.CaptureFixture) -> None:
    jobs = [_record(), _record("U;F"), _record("Fr;Cl"), _record("I;C;H")]
    with pytest.raises(UnsupportedElementsError, match="GFN2-xTB"):
        filter_unsupported_preopt_elements(jobs, CFG)
    kept = filter_unsupported_preopt_elements(jobs, CFG, skip_unsupported=True)
    assert [j.elements for j in kept] == ["O;H;H", "I;C;H"]
    assert (
        "2 jobs contain elements GFN2-xTB does not support" in capsys.readouterr().out
    )
    assert filter_unsupported_preopt_elements(jobs, {"engine": "orca"}) == jobs


def test_filter_gxtb_keeps_actinides_and_gfn2_points_to_it(
    capsys: pytest.CaptureFixture,
) -> None:
    jobs = [_record(), _record("U;F"), _record("Fr;Cl"), _record("Rf;Cl")]
    gxtb_cfg = {**CFG, "xtb_method": "gxtb"}
    assert filter_unsupported_preopt_elements(jobs[:3], gxtb_cfg) == jobs[:3]
    with pytest.raises(UnsupportedElementsError, match="g-xTB.*Rf"):
        filter_unsupported_preopt_elements(jobs, gxtb_cfg)
    capsys.readouterr()
    filter_unsupported_preopt_elements(jobs[:3], CFG, skip_unsupported=True)
    assert "pass --xtb-method gxtb" in capsys.readouterr().out
    filter_unsupported_preopt_elements([_record("Eu;Cl")], CFG, skip_unsupported=True)
    out = capsys.readouterr().out
    assert "(Eu: 1)" in out and "pass --xtb-method gxtb" in out
    assert filter_unsupported_preopt_elements([_record("Eu;Cl")], gxtb_cfg)
    # Rf is beyond g-xTB too, so the hint would be wrong.
    filter_unsupported_preopt_elements(jobs, CFG, skip_unsupported=True)
    assert "pass --xtb-method gxtb" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--engine", "xtb"],  # needs --use-parsl
        ["--engine", "xtb", "--use-parsl", "--optimizer", "sella"],
        ["--engine", "xtb", "--use-parsl", "--preopt", "gxtb"],
        ["--engine", "xtb", "--use-parsl", "--nbo"],
        ["--engine", "xtb", "--use-parsl", "--mbis"],
        ["--engine", "xtb", "--use-parsl", "--simple-input", "x2c"],
        ["--engine", "xtb", "--use-parsl", "--mem-per-job", "1000"],
        ["--xtb-grad"],
        ["--xtb-path", "/x"],
    ],
)
def test_cli_rejects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["submit_jobs", "x.db", str(tmp_path), *argv])
    with pytest.raises(SystemExit) as exc:
        submit_jobs.main()
    assert exc.value.code == 2


def _db(tmp_path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "charge": [0, 0],
            "spin": [1, 1],
            "geom": ["O 0 0 0.1\nH 0 0.7 -0.5\nH 0 -0.7 -0.5", "H 0 0 0\nH 0 0 0.74"],
        }
    )
    return Path(
        create_workflow_db(frame, str(tmp_path / "w.db"), geometry_column="geom")
    )


def test_traditional_mode_refuses_xtb(tmp_path: Path) -> None:
    with ArchitectorWorkflow(_db(tmp_path)) as wf:
        with pytest.raises(ValueError, match="only supported in Parsl mode"):
            submit_batch(wf, tmp_path / "jobs", batch_size=1, orca_config=CFG)


def test_engine_column_migrates_and_is_written(tmp_path: Path) -> None:
    assert "engine" in _METRIC_COLUMNS
    db = _db(tmp_path)
    conn = sqlite3.connect(db)
    if "engine" in {r[1] for r in conn.execute("PRAGMA table_info(structures)")}:
        conn.execute("ALTER TABLE structures DROP COLUMN engine")
        conn.commit()
    conn.close()
    with ArchitectorWorkflow(db) as wf:
        jobs = wf.get_jobs_by_status(JobStatus.TO_RUN)
        assert [j.engine for j in jobs] == [None, None]
        wf.update_job_metrics_bulk(
            [{"job_id": jobs[0].id, "engine": "xtb", "final_energy": -5.0}]
        )
        by_id = {j.id: j for j in wf.get_jobs_by_status(JobStatus.TO_RUN)}
        assert by_id[jobs[0].id].engine == "xtb" and by_id[jobs[1].id].engine is None


def test_dashboard_metrics_and_collector(fake_xtb: str, tmp_path: Path) -> None:
    db = _db(tmp_path)
    cfg = {"engine": "xtb", "xtb_path": fake_xtb}
    with ArchitectorWorkflow(db) as wf:
        jobs = wf.get_jobs_by_status(JobStatus.TO_RUN, include_geometry=True)
        updates = []
        for job in jobs:
            job_dir = prepare_job_directory(job, tmp_path / "jobs", orca_config=cfg)
            assert run_xtb_in_job_dir(job_dir, 0, 1, xtb_path=fake_xtb, threads=2) == 0
            metrics = _extract_metrics_from_dir(job_dir)
            assert metrics["error"] is None and metrics["engine"] == "xtb"
            assert metrics["final_energy"] == -5.0 and metrics["n_cores"] == 2
            updates.append({"job_id": job.id, "job_dir": str(job_dir), "engine": "xtb"})
        wf.update_job_metrics_bulk(updates)
        wf.update_status_bulk([j.id for j in jobs], JobStatus.COMPLETED)
    table = collect(db, tmp_path / "jobs")
    assert len(table) == 5 and sorted(table.groupby("orig_index").size()) == [2, 3]
    assert {"charge_e", "dipole_z_au", "quadrupole_xy_au", "energy_eh", "z"} <= set(
        table
    )
    row = table[(table.orig_index == 1) & (table.atom_index == 1)].iloc[0]
    assert row.symbol == "H" and row.quadrupole_xy_au == 0.2 and row.dipole_z_au == 0.01
    # A moved corpus resolves by basename under the new root.
    (tmp_path / "jobs").rename(tmp_path / "moved")
    assert len(collect(db, tmp_path / "moved")) == 5

    missing = _extract_metrics_from_dir(tmp_path)
    assert "error" in missing  # not an xTB dir: ORCA parser path, no crash


def _completed_xtb_db(fake_xtb: str, tmp_path: Path) -> tuple[Path, Path]:
    """A two-row xTB database with finished job dirs and no metrics extracted yet."""
    db = _db(tmp_path)
    cfg = {"engine": "xtb", "xtb_path": fake_xtb}
    with ArchitectorWorkflow(db) as wf:
        jobs = wf.get_jobs_by_status(JobStatus.TO_RUN, include_geometry=True)
        updates = []
        for job in jobs:
            job_dir = prepare_job_directory(job, tmp_path / "jobs", orca_config=cfg)
            assert run_xtb_in_job_dir(job_dir, 0, 1, xtb_path=fake_xtb) == 0
            updates.append({"job_id": job.id, "job_dir": str(job_dir)})
        wf.update_job_metrics_bulk(updates)
        wf.update_status_bulk([j.id for j in jobs], JobStatus.COMPLETED)
    return db, tmp_path / "jobs"


def test_backfill_extracts_xtb_rows_once(
    fake_xtb: str, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    db, root = _completed_xtb_db(fake_xtb, tmp_path)
    with ArchitectorWorkflow(db) as wf:
        backfill_metrics(wf, root, workers=1)
        rows = wf._execute_with_retry(
            "SELECT engine, final_energy, max_forces FROM structures"
        ).fetchall()
        assert [tuple(r) for r in rows] == [("xtb", -5.0, None)] * 2
        capsys.readouterr()
        # max_forces stays NULL for xTB rows; that must not queue them again.
        backfill_metrics(wf, root, workers=1)
        assert "All completed jobs already have metrics" in capsys.readouterr().out


def test_metrics_summaries_include_xtb_rows(
    fake_xtb: str, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    db, root = _completed_xtb_db(fake_xtb, tmp_path)
    with ArchitectorWorkflow(db) as wf:
        backfill_metrics(wf, root, workers=1)
        capsys.readouterr()
        print_metrics_summary(wf)
        out = capsys.readouterr().out
        assert "Final Energy (Eh)" in out and "Total jobs with metrics: 2" in out
        assert "Max Forces" not in out and "nan" not in out
        stats = compute_metrics_stats(wf)
    assert stats["final_energy_mean"] == -5.0 and stats["n_completed_with_forces"] == 0
    assert "max_forces_mean" not in stats


def test_purge_marker_keeps_xtb_failure_reason(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = prepare_job_directory(
        _record(), tmp_path, orca_config={"engine": "xtb", "xtb_path": fake_xtb}
    )
    assert _extract_failure_info(job)["failure_reason"] is None
    monkeypatch.setenv("FAKE_XTB_MODE", "xtb_error")
    assert run_xtb_in_job_dir(job, 0, 1, xtb_path=fake_xtb) == 1
    info = _extract_failure_info(job)
    assert info["failure_reason"].startswith("xTB failed: RuntimeError: xtb: fake root")
    assert info["scf_steps"] is None
