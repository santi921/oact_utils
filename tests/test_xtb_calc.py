"""xTB engine single point and property parsing (GFN2 JSON, g-xTB text): fake and native."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from oact_utilities.core.preopt.elements import UnsupportedElementsError
from oact_utilities.core.xtb.calc import XTBOUT_JSON, run_xtb_singlepoint
from oact_utilities.core.xtb.parse import (
    BOHR_PER_ANGSTROM,
    QUADRUPOLE_ORDER,
    XtbProps,
    dipole_check_limit,
    read_gxtb_output,
    read_xtbout_json,
    xtb_db_fields,
)

WATER = "3\n\nO 0 0 0.12\nH 0 0.76 -0.48\nH 0 -0.76 -0.48\n"
H3O = "4\n\nO 0.3 0.2 1.1\nH 1.237 0.2 0.85\nH -0.1685 1.0114 0.85\nH -0.1685 -0.6114 0.85\n"
OH = "2\n\nO 0.5 0.3 0.2\nH 0.5 0.3 1.17\n"

NATIVE = (
    os.environ.get("XTB_PATH") or os.environ.get("GXTB_PATH") or shutil.which("xtb")
)
needs_xtb = pytest.mark.skipif(NATIVE is None, reason="no xtb binary: set XTB_PATH")
GXTB = os.environ.get("GXTB_PATH")
needs_gxtb = pytest.mark.skipif(GXTB is None, reason="no g-xTB build: set GXTB_PATH")
UF = "2\n\nU 0.3 -0.2 0.1\nF 0.3 -0.2 2.12\n"
EUCL3 = "4\n\nEu 0 0 0\nCl 2.5 0 0\nCl -1.25 2.165 0\nCl -1.25 -2.165 0\n"
FMCL4 = (
    "5\n\nFm 0 0 0\nCl 1.5 1.5 1.5\nCl -1.5 -1.5 1.5\n"
    "Cl 1.5 -1.5 -1.5\nCl -1.5 1.5 -1.5\n"
)
# Verbatim from xtb 6.7.1 --gxtb --verbose --quadrupole on UF (quartet).
GXTB_UF_OUT = """\
   * xtb version 6.7.1 (30c6303) compiled by 'runner' on 2026-05-14
         :: total energy            -576.663874067922 Eh    ::
         :: gradient norm              0.012345678901 Eh/a0 ::
         :: HOMO-LUMO gap              4.575431827102 eV    ::
Atomic dipole moments (in atomic units):
---------------------------------------------------------
     #    Z                 x            y            z
---------------------------------------------------------
     1   92 U        0.000000    -0.000000     0.288068
     2    9 F        0.000000    -0.000000     0.072112
---------------------------------------------------------
           total     0.000000    -0.000000    -1.064599
---------------------------------------------------------
         |total|     1.064599     2.705940 Debye

Atomic quadrupole moments (in atomic units):
-----------------------------------------------------------------------------------
     #    Z              xx         xy         yy         xz         yz         zz
-----------------------------------------------------------------------------------
     1   92 U       -1.7349     0.0652    -0.3381     0.0000     0.0000     2.0730
     2    9 F        0.0074     0.0003     0.0130    -0.0000    -0.0000    -0.0203
-----------------------------------------------------------------------------------
           total     0.9177     0.0654     2.3202    -1.8106     1.2071    -3.2379
-----------------------------------------------------------------------------------
"""


def test_flags_restricted_singlet_and_uhf(fake_xtb: str, tmp_path: Path) -> None:
    run = run_xtb_singlepoint(WATER, 0, 1, tmp_path / "a", xtb_path=fake_xtb)
    assert run.flags[:2] == ["--gfn", "2"] and "--json" in run.flags
    assert "--uhf" not in run.flags and "--grad" not in run.flags
    assert "--acc" not in run.flags  # xtb's default SCF accuracy
    assert (run.workdir / XTBOUT_JSON).is_file()
    run = run_xtb_singlepoint(
        OH,
        0,
        2,
        tmp_path / "b",
        xtb_path=fake_xtb,
        grad=True,
        scf_iterations=77,
        accuracy=0.01,
    )
    args = (run.workdir / "args.log").read_text()
    assert "--uhf 1" in args and "--grad" in args and "--iterations 77" in args
    assert "--acc 0.01" in args


def test_workdir_is_cleared(fake_xtb: str, tmp_path: Path) -> None:
    work = tmp_path / "w"
    work.mkdir()
    (work / "xtbrestart").write_text("stale")
    (work / "junk").write_text("x")
    run_xtb_singlepoint(WATER, 0, 1, work, xtb_path=fake_xtb)
    assert not (work / "junk").exists()
    assert (work / "xtbrestart").read_text() == "restart"


def test_scf_failure_is_seeded_and_rerun(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_MODE", "scf_fail_first")
    run = run_xtb_singlepoint(WATER, 0, 1, tmp_path / "w", xtb_path=fake_xtb)
    assert "scf_seed" in run.detail
    assert "--etemp 3000" in (run.workdir / "scf_seed" / "args.log").read_text()


def test_error_carries_xtb_root_cause(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_MODE", "xtb_error")
    with pytest.raises(RuntimeError, match="xtb: fake root cause"):
        run_xtb_singlepoint(WATER, 0, 1, tmp_path / "w", xtb_path=fake_xtb)


def test_unsupported_element_and_method(fake_xtb: str, tmp_path: Path) -> None:
    with pytest.raises(UnsupportedElementsError, match="GFN2-xTB.*U"):
        run_xtb_singlepoint(
            "2\n\nU 0 0 0\nF 0 0 2\n", 0, 4, tmp_path, xtb_path=fake_xtb
        )
    with pytest.raises(UnsupportedElementsError, match="GFN2-xTB.*Eu"):
        run_xtb_singlepoint(EUCL3, 0, 7, tmp_path, xtb_path=fake_xtb)
    with pytest.raises(ValueError, match="unknown xtb method"):
        run_xtb_singlepoint(WATER, 0, 1, tmp_path, xtb_path=fake_xtb, method="gfn1")
    with pytest.raises(UnsupportedElementsError, match="g-xTB.*Rf"):
        run_xtb_singlepoint(
            "1\n\nRf 0 0 0\n", 0, 1, tmp_path, xtb_path=fake_xtb, method="gxtb"
        )


def test_gxtb_runs_actinide_and_reads_text(fake_xtb: str, tmp_path: Path) -> None:
    run = run_xtb_singlepoint(
        UF, 0, 4, tmp_path / "w", xtb_path=fake_xtb, method="gxtb"
    )
    assert run.flags[0] == "--gxtb" and "--json" not in run.flags
    assert {"--verbose", "--quadrupole", "--uhf"} <= set(run.flags)
    props = read_gxtb_output(run.workdir, UF, 0, 4, run.flags)
    assert props.method == "gxtb" and props.symbols == ["U", "F"]
    assert props.energy_eh == -5.0 and props.homo_lumo_gap_ev == 4.2
    assert props.xtb_version == "6.7.1 (fake)"
    assert props.dipole_check_au < 1e-6
    assert props.atomic_quadrupoles_au[1] == [0.1, 0.2, 0.3, 0.4, 0.5, -0.4]


def test_gxtb_scf_failure_is_seeded_and_rerun(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_XTB_MODE", "scf_fail_first")
    run = run_xtb_singlepoint(
        UF, 0, 4, tmp_path / "w", xtb_path=fake_xtb, method="gxtb"
    )
    assert "scf_seed" in run.detail and (run.workdir / "charges").is_file()


@pytest.mark.parametrize("method", ["gfn2", "gxtb"])
def test_spin_state_xtb_ran_must_match_multiplicity(
    fake_xtb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    # xtb without --uhf picks a doublet for an odd-electron molecule and exits 0.
    monkeypatch.setenv("FAKE_XTB_UNPAIRED", "1")
    run = run_xtb_singlepoint(
        OH, 0, 1, tmp_path / "w", xtb_path=fake_xtb, method=method
    )
    with pytest.raises(ValueError, match="1 unpaired electron.*multiplicity 1 needs 0"):
        if method == "gxtb":
            read_gxtb_output(run.workdir, OH, 0, 1)
        else:
            read_xtbout_json(run.workdir / XTBOUT_JSON, OH, 0, 1)


def _gxtb_dir(tmp_path: Path, out: str = GXTB_UF_OUT) -> Path:
    (tmp_path / "xtb.out").write_text(out)
    (tmp_path / "charges").write_text("    0.37324753\n   -0.37324753\n")
    return tmp_path


def test_gxtb_text_parse_of_real_output(tmp_path: Path) -> None:
    props = read_gxtb_output(_gxtb_dir(tmp_path), UF, 0, 4)
    assert props.energy_eh == -576.663874067922
    assert props.homo_lumo_gap_ev == 4.575431827102
    assert props.xtb_version == "6.7.1 (30c6303)"
    assert props.charges_e == [0.37324753, -0.37324753]
    assert props.atomic_dipoles_au[0] == [0.0, -0.0, 0.288068]
    assert props.atomic_quadrupoles_au[0] == [-1.7349, 0.0652, -0.3381, 0.0, 0.0, 2.073]
    assert props.molecular_dipole_au == [0.0, -0.0, -1.064599]
    # sum(q r + mu) against the printed total: limited by the 6 printed decimals.
    assert props.dipole_check_au < 2e-6


def test_gxtb_overflowed_quadrupole_total_is_ignored(tmp_path: Path) -> None:
    # xtb prints asterisks in the molecular quadrupole of a charged structure far from the
    # origin; the row is not used, so the per-atom values must still be read.
    total = "           total     0.9177     0.0654     2.3202    -1.8106     1.2071    -3.2379"
    assert total in GXTB_UF_OUT
    out = GXTB_UF_OUT.replace(
        total, "           total" + " **********" * 3 + "-1.8106**********"
    )
    props = read_gxtb_output(_gxtb_dir(tmp_path, out), UF, 0, 4)
    assert props.atomic_quadrupoles_au[1] == [
        0.0074,
        0.0003,
        0.013,
        -0.0,
        -0.0,
        -0.0203,
    ]
    assert props.molecular_dipole_au == [0.0, -0.0, -1.064599]


def test_gxtb_text_mismatch_raises(tmp_path: Path) -> None:
    work = _gxtb_dir(tmp_path)
    with pytest.raises(ValueError, match="2 values for 3 atoms"):
        read_gxtb_output(work, WATER, 0, 1)
    (work / "charges").write_text("0.1\n0.2\n0.3\n")
    with pytest.raises(ValueError, match="does not match the 3 input atoms"):
        read_gxtb_output(work, WATER, 0, 1)
    (work / "charges").write_text("0.1\n")
    with pytest.raises(ValueError, match="1 values for 2 atoms"):
        read_gxtb_output(work, UF, 0, 4)
    _gxtb_dir(tmp_path, GXTB_UF_OUT.replace("92 U ", "92 Pu"))
    with pytest.raises(ValueError, match="does not match"):
        read_gxtb_output(work, UF, 0, 4)
    _gxtb_dir(tmp_path, GXTB_UF_OUT.split("Atomic quadrupole")[0])
    with pytest.raises(ValueError, match="no 'Atomic quadrupole moments' table"):
        read_gxtb_output(work, UF, 0, 4)


def _raw(n: int, dipole: list[float]) -> dict:
    return {
        "total energy": -1.0,
        "HOMO-LUMO gap / eV": 2.0,
        "dipole / a.u.": dipole,
        "partial charges": [0.5, -0.5][:n],
        "atomic dipole moments": [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]][:n],
        "atomic quadrupole moments": [[1, 2, 3, 4, 5, 6]] * n,
        "xtb version": "x",
    }


def test_dipole_check_uses_bohr_and_atomic_dipoles(tmp_path: Path) -> None:
    xyz = "2\n\nH 0 0 0\nF 0 0 1.0\n"
    exact = [0.1, 0.2, -0.5 * BOHR_PER_ANGSTROM]
    path = tmp_path / "xtbout.json"
    path.write_text(json.dumps(_raw(2, exact)))
    props = read_xtbout_json(path, xyz, 0, 1)
    assert props.dipole_check_au < 1e-12
    assert (
        props.quadrupole_order
        == list(QUADRUPOLE_ORDER)
        == ["xx", "xy", "yy", "xz", "yz", "zz"]
    )
    assert props.atomic_quadrupoles_au[1] == [1, 2, 3, 4, 5, 6]
    # Reading the coordinates in Angstrom instead of Bohr would be off by this much.
    path.write_text(json.dumps(_raw(2, [0.1, 0.2, -0.5])))
    assert read_xtbout_json(path, xyz, 0, 1).dipole_check_au == pytest.approx(
        0.5 * (BOHR_PER_ANGSTROM - 1)
    )


def test_dipole_check_limit_scales_with_structure_size() -> None:
    pair = np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0]])
    assert dipole_check_limit(pair) == pytest.approx(4e-4)
    # Ten times the extent tolerates ten times the charge-noise residual.
    assert dipole_check_limit(pair * 10) == pytest.approx(4e-3)
    # A single atom has no extent; the limit stays finite and positive.
    assert dipole_check_limit(np.zeros((1, 3))) == pytest.approx(1e-4)


def test_atom_count_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "xtbout.json"
    path.write_text(json.dumps(_raw(2, [0, 0, 0])))
    with pytest.raises(ValueError, match="do not match 3 atoms"):
        read_xtbout_json(path, WATER, 0, 1)


def test_props_roundtrip_and_db_fields(tmp_path: Path) -> None:
    assert xtb_db_fields(tmp_path) == {}
    path = tmp_path / "xtbout.json"
    path.write_text(json.dumps(_raw(2, [0, 0, 0])))
    grad = np.array([[0.0, 0.0, 0.3], [0.0, 0.4, 0.0]])
    props = read_xtbout_json(path, "2\n\nH 0 0 0\nF 0 0 1\n", 0, 1, gradient=grad)
    props.seconds, props.threads = 1.5, 2
    props.write(tmp_path)
    assert XtbProps.read(tmp_path) == props
    assert xtb_db_fields(tmp_path) == {
        "engine": "xtb",
        "final_energy": -1.0,
        "wall_time": 1.5,
        "n_cores": 2,
        "force_max": pytest.approx(0.4),
    }


@pytest.mark.xtb
@needs_xtb
@pytest.mark.parametrize(
    ("xyz", "charge", "mult"),
    [
        (WATER, 0, 1),
        (H3O, 1, 1),
        (OH, 0, 2),
        (OH, -1, 1),
        ("2\n\nH 0 0 0\nI 0 0 1.61\n", 0, 1),
    ],
)
def test_native_multipole_conventions(
    tmp_path: Path, xyz: str, charge: int, mult: int
) -> None:
    # Tight SCF makes the printed charges and dipole agree closely enough to test conventions.
    run = run_xtb_singlepoint(
        xyz, charge, mult, tmp_path / "w", xtb_path=NATIVE, grad=True, accuracy=0.01
    )
    props = read_xtbout_json(run.workdir / XTBOUT_JSON, xyz, charge, mult)
    assert props.dipole_check_au < 1e-5
    assert props.dipole_check_au < props.dipole_check_limit_au
    assert sum(props.charges_e) == pytest.approx(charge, abs=1e-6)
    theta = np.array(props.atomic_quadrupoles_au)
    # xx + yy + zz at positions 0, 2, 5 of the packed order: traceless per atom.
    assert np.abs(theta[:, [0, 2, 5]].sum(1)).max() < 1e-6
    assert (run.workdir / "in.engrad").is_file()


@pytest.mark.xtb
@needs_xtb
def test_native_scf_failure_reports_xtb_message(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="did not converge"):
        run_xtb_singlepoint(
            WATER, 0, 1, tmp_path / "w", xtb_path=NATIVE, scf_iterations=2
        )


@pytest.mark.gxtb
@needs_gxtb
@pytest.mark.parametrize(
    ("xyz", "charge", "mult"),
    [
        (WATER, 0, 1),
        (H3O, 1, 1),
        (OH, 0, 2),
        (UF, 0, 4),
        ("3\n\nU 0.1 0.2 0\nO 0.1 0.2 1.70\nO 0.1 0.2 -1.70\n", 2, 1),
        (FMCL4, -2, 3),
        (EUCL3, 0, 7),
        (EUCL3.replace("Eu", "Ce"), 0, 2),
    ],
)
def test_native_gxtb_multipoles(
    tmp_path: Path, xyz: str, charge: int, mult: int
) -> None:
    run = run_xtb_singlepoint(
        xyz, charge, mult, tmp_path / "w", xtb_path=GXTB, method="gxtb", grad=True
    )
    props = read_gxtb_output(run.workdir, xyz, charge, mult, run.flags)
    assert props.dipole_check_au < 1e-5
    assert sum(props.charges_e) == pytest.approx(charge, abs=1e-6)
    theta = np.array(props.atomic_quadrupoles_au)
    # Traceless per atom, to the 4 printed decimals.
    assert np.abs(theta[:, [0, 2, 5]].sum(1)).max() < 2e-4
    assert props.xtb_version and (run.workdir / "in.engrad").is_file()


@pytest.mark.gxtb
@needs_gxtb
def test_native_gxtb_atomic_multipoles_rotate_as_tensors(tmp_path: Path) -> None:
    from scipy.spatial.transform import Rotation

    symbols = ["U", "O", "O", "F", "Cl"]
    coords = np.array(
        [
            [0.2, 0.1, 0],
            [0.2, 0.1, 1.75],
            [0.2, 0.1, -1.75],
            [2.3, 0.1, 0.2],
            [0.2, 2.7, -0.1],
        ]
    )
    rot = Rotation.from_euler("zyx", [37, 61, -23], degrees=True).as_matrix()

    def run(xyz_coords: np.ndarray, name: str) -> XtbProps:
        xyz = f"{len(symbols)}\n\n" + "".join(
            f"{s} {x:.10f} {y:.10f} {z:.10f}\n"
            for s, (x, y, z) in zip(symbols, xyz_coords)
        )
        work = run_xtb_singlepoint(
            xyz, 0, 1, tmp_path / name, xtb_path=GXTB, method="gxtb"
        )
        return read_gxtb_output(work.workdir, xyz, 0, 1)

    def tensor(packed: list[float]) -> np.ndarray:
        xx, xy, yy, xz, yz, zz = packed
        return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])

    a, b = run(coords, "a"), run(coords @ rot.T, "b")
    assert np.allclose(a.charges_e, b.charges_e, atol=1e-6)
    assert np.allclose(
        np.array(a.atomic_dipoles_au) @ rot.T, b.atomic_dipoles_au, atol=5e-6
    )
    for before, after in zip(a.atomic_quadrupoles_au, b.atomic_quadrupoles_au):
        assert np.allclose(rot @ tensor(before) @ rot.T, tensor(after), atol=5e-4)


@pytest.mark.gxtb
@needs_gxtb
def test_native_gxtb_scf_failure_reports_xtb_message(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="SCF not converged"):
        run_xtb_singlepoint(
            UF, 0, 4, tmp_path / "w", xtb_path=GXTB, method="gxtb", scf_iterations=2
        )


@pytest.mark.xtb
@needs_xtb
def test_native_gfn2_rejects_singlet_label_on_a_radical(tmp_path: Path) -> None:
    run = run_xtb_singlepoint(OH, 0, 1, tmp_path / "w", xtb_path=NATIVE)
    with pytest.raises(ValueError, match="1 unpaired electron"):
        read_xtbout_json(run.workdir / XTBOUT_JSON, OH, 0, 1)


@pytest.mark.gxtb
@needs_gxtb
def test_native_gxtb_rejects_singlet_label_on_a_radical(tmp_path: Path) -> None:
    run = run_xtb_singlepoint(OH, 0, 1, tmp_path / "w", xtb_path=GXTB, method="gxtb")
    with pytest.raises(ValueError, match="1 unpaired electron"):
        read_gxtb_output(run.workdir, OH, 0, 1)


@pytest.mark.gxtb
@needs_gxtb
def test_native_gxtb_charged_structure_far_from_origin(tmp_path: Path) -> None:
    # H3O+ shifted 100 Angstrom: the molecular quadrupole overflows its printed field.
    lines = H3O.splitlines()
    shifted = "\n".join(
        lines[:2]
        + [
            f"{s} {float(x) + 100.0} {float(y) + 100.0} {float(z) + 100.0}"
            for s, x, y, z in (ln.split() for ln in lines[2:])
        ]
    )
    run = run_xtb_singlepoint(
        shifted + "\n", 1, 1, tmp_path / "w", xtb_path=GXTB, method="gxtb"
    )
    assert "*" in (run.workdir / "xtb.out").read_text().split("Atomic quadrupole")[-1]
    props = read_gxtb_output(run.workdir, shifted + "\n", 1, 1)
    home = run_xtb_singlepoint(H3O, 1, 1, tmp_path / "h", xtb_path=GXTB, method="gxtb")
    ref = read_gxtb_output(home.workdir, H3O, 1, 1)
    assert np.allclose(props.charges_e, ref.charges_e, atol=1e-6)
    assert np.allclose(
        props.atomic_quadrupoles_au, ref.atomic_quadrupoles_au, atol=2e-4
    )
    assert props.dipole_check_au < props.dipole_check_limit_au
