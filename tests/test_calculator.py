"""Tests for ORCA calculator setup and UKS symmetry breaking."""

import pytest
from ase import Atoms

from oact_utilities.core.orca.calc import (
    ACTINIDE_LIST,
    ECP_SIZE,
    get_mem_estimate,
    get_orca_blocks,
    get_symm_break_block,
)

# ---------------------------------------------------------------------------
# ECP_SIZE dict integrity
# ---------------------------------------------------------------------------


def test_ecp_size_covers_all_ranges():
    """ECP_SIZE must include entries for Z=37-86 (def2) and Z=87-102 (heavy)."""
    # def2 range
    for z in range(37, 87):
        assert z in ECP_SIZE, f"Missing ECP_SIZE entry for Z={z}"
    # heavy elements
    for z in range(87, 103):
        assert z in ECP_SIZE, f"Missing ECP_SIZE entry for Z={z}"


# ---------------------------------------------------------------------------
# get_symm_break_block
# ---------------------------------------------------------------------------


def test_symm_break_block_simple_molecule():
    """Verify LUMO index for a simple molecule (H2, charge=0)."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    block = get_symm_break_block(h2, charge=0)
    # H2: 2 electrons, no ECP → LUMO index = 1
    assert "rotate {0, 1, 20, 1, 1}" in block


def test_symm_break_block_respects_charge():
    """Charge should reduce electron count and shift LUMO index."""
    # Li2 neutral: 6 electrons → LUMO = 3
    li2 = Atoms("Li2", positions=[[0, 0, 0], [0, 0, 2.67]])
    block_neutral = get_symm_break_block(li2, charge=0)
    assert "rotate {2, 3, 20, 1, 1}" in block_neutral

    # Li2 with charge +2: 4 electrons → LUMO = 2
    block_charged = get_symm_break_block(li2, charge=2)
    assert "rotate {1, 2, 20, 1, 1}" in block_charged


def test_symm_break_block_all_electron_elements():
    """All-electron elements should NOT have ECP electrons subtracted."""
    # UO2: U (Z=92) + 2×O (Z=8) = 108 electrons
    # Without all-electron flag: U has ECP_SIZE=78 → 108-78=30 → LUMO=15
    # With all-electron flag for U: 108-0=108 → LUMO=54
    uo2 = Atoms("UO2", positions=[[0, 0, 0], [0, 0, 1.8], [0, 0, -1.8]])

    block_with_ecp = get_symm_break_block(uo2, charge=0)
    block_all_electron = get_symm_break_block(
        uo2, charge=0, all_electron_elements={"U"}
    )

    # These should differ because U's 78 ECP electrons change the LUMO index
    assert block_with_ecp != block_all_electron


# ---------------------------------------------------------------------------
# get_orca_blocks — actinide singlet detection
# ---------------------------------------------------------------------------


def _make_uo2(charge: int = 0) -> Atoms:
    """Helper: create a UO2 molecule."""
    return Atoms("UO2", positions=[[0, 0, 0], [0, 0, 1.8], [0, 0, -1.8]])


def _make_water() -> Atoms:
    """Helper: water molecule (H2O)."""
    return Atoms("OH2", positions=[[0, 0, 0], [0, 0, 0.96], [0.93, 0, -0.24]])


def test_actinide_singlet_gets_uks():
    """Actinide singlet (mult=1) should automatically get UKS + rotate block."""
    atoms = _make_uo2()
    simple, blocks = get_orca_blocks(atoms, mult=1, charge=0)
    assert "UKS" in simple
    assert any("rotate" in b for b in blocks)


def test_actinide_non_singlet_no_uks():
    """Actinide with mult > 1 should NOT get automatic UKS symmetry breaking."""
    atoms = _make_uo2()
    simple, blocks = get_orca_blocks(atoms, mult=3, charge=0)
    assert "UKS" not in simple
    assert not any("rotate" in b for b in blocks)


def test_non_actinide_singlet_no_uks():
    """Non-actinide singlet should NOT get UKS."""
    h2o = _make_water()
    simple, blocks = get_orca_blocks(h2o, mult=1, charge=0)
    assert "UKS" not in simple
    assert not any("rotate" in b for b in blocks)


def test_actinide_singlet_charge_passed_to_rotate():
    """Charge should propagate into the rotate block LUMO calculation."""
    atoms = _make_uo2()
    _, blocks_neutral = get_orca_blocks(atoms, mult=1, charge=0)
    _, blocks_charged = get_orca_blocks(atoms, mult=1, charge=2)

    # Extract rotate blocks
    rotate_neutral = [b for b in blocks_neutral if "rotate" in b]
    rotate_charged = [b for b in blocks_charged if "rotate" in b]

    assert len(rotate_neutral) == 1
    assert len(rotate_charged) == 1
    # Different charge → different LUMO index → different rotate block
    assert rotate_neutral[0] != rotate_charged[0]


def test_all_actinides_detected():
    """Every element in ACTINIDE_LIST should trigger UKS for singlets."""
    for elem in ACTINIDE_LIST:
        atoms = Atoms(elem, positions=[[0, 0, 0]])
        simple, blocks = get_orca_blocks(atoms, mult=1, charge=0)
        assert "UKS" in simple, f"UKS not added for singlet {elem}"
        assert any(
            "rotate" in b for b in blocks
        ), f"Rotate block missing for singlet {elem}"


# ---------------------------------------------------------------------------
# opt_level tests
# ---------------------------------------------------------------------------


def test_opt_level_normal():
    """opt_level='normal' produces 'Opt' keyword."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, opt=True, opt_level="normal")
    assert " Opt " in simple or simple.endswith(" Opt") or "Opt " in simple


def test_opt_level_tight():
    """opt_level='tight' produces 'TightOpt' keyword."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, opt=True, opt_level="tight")
    assert "TightOpt" in simple


def test_opt_level_verytight():
    """opt_level='verytight' produces 'VeryTightOpt' keyword."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, opt=True, opt_level="verytight")
    assert "VeryTightOpt" in simple


def test_opt_level_loose():
    """opt_level='loose' produces 'LooseOpt' keyword."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, opt=True, opt_level="loose")
    assert "LooseOpt" in simple


def test_opt_false_ignores_level():
    """opt=False should not include any Opt keyword regardless of opt_level."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, opt=False, opt_level="tight")
    assert "Opt" not in simple


# Double-UKS prevention (ks_method + actinide singlet auto-detection)
# ---------------------------------------------------------------------------


def test_explicit_uks_no_duplicate():
    """Explicit ks_method='uks' on actinide singlet should NOT produce 'UKS UKS'."""
    atoms = _make_uo2()
    simple, blocks = get_orca_blocks(atoms, mult=1, charge=0, ks_method="uks")
    # Count occurrences of UKS in the simple input
    uks_count = simple.upper().split().count("UKS")
    assert uks_count == 1, f"Expected 1 UKS, got {uks_count}: {simple}"
    # Rotate block should still be present (symmetry breaking still needed)
    assert any("rotate" in b for b in blocks)


def test_explicit_rks_still_gets_uks_for_actinide_singlet():
    """Explicit ks_method='rks' on actinide singlet should still add UKS (auto-detection)."""
    atoms = _make_uo2()
    simple, blocks = get_orca_blocks(atoms, mult=1, charge=0, ks_method="rks")
    # Auto-detection should add UKS even though RKS was requested
    assert "UKS" in simple
    assert "RKS" in simple
    # Rotate block should be present
    assert any("rotate" in b for b in blocks)


def test_ks_method_appended_to_simple_input():
    """Explicit ks_method should appear in the simple input line."""
    atoms = _make_uo2()
    # Non-singlet with explicit UKS (no auto-detection)
    simple, _ = get_orca_blocks(atoms, mult=3, charge=0, ks_method="uks")
    assert "UKS" in simple

    # Non-actinide with explicit ROKS
    h2o = _make_water()
    simple, _ = get_orca_blocks(h2o, mult=3, charge=0, ks_method="roks")
    assert "ROKS" in simple


# ---------------------------------------------------------------------------
# TRAH fallback toggle
# ---------------------------------------------------------------------------


def test_templates_disable_trah_by_default():
    """Every template carries NoTRAH and NOSOSCF unless trah=True is requested."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for template in ("omol", "omol_base", "x2c"):
        simple, _ = get_orca_blocks(h2, simple_input=template)
        assert "NoTRAH" in simple.split()
        assert "NOSOSCF" in simple.split()


def test_trah_removes_notrah_and_nososcf():
    """trah=True drops both keywords and leaves the rest of the line intact."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for template in ("omol", "omol_base", "x2c"):
        simple, _ = get_orca_blocks(h2, simple_input=template, trah=True)
        tokens = simple.split()
        assert "NoTRAH" not in tokens
        assert "NOSOSCF" not in tokens
        assert "RIJCOSX" in tokens


def test_trah_combines_with_kdiis():
    """trah and KDIIS are independent switches."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    simple, _ = get_orca_blocks(h2, diis_option="KDIIS", trah=True)
    tokens = simple.split()
    assert "KDIIS" in tokens and "DIIS" not in tokens
    assert "NoTRAH" not in tokens


# ---------------------------------------------------------------------------
# Static electric field
# ---------------------------------------------------------------------------


def test_no_efield_by_default():
    """No template writes an EField line unless efield is given."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for template in ("omol", "omol_base", "x2c", "dk3"):
        _, blocks = get_orca_blocks(h2, simple_input=template)
        assert not any("EField" in b for b in blocks)


def test_efield_adds_its_own_scf_block():
    """efield is written as a separate %scf block; the template's block is untouched."""
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for template in ("omol", "omol_base", "x2c", "dk3"):
        _, reference = get_orca_blocks(h2, simple_input=template)
        _, blocks = get_orca_blocks(h2, simple_input=template, efield=(0.0, 0.0, 0.002))
        assert "%scf\n  EField 0, 0, 0.002\nend" in blocks
        assert [b for b in blocks if "EField" not in b] == reference


def test_efield_keeps_sign_and_precision():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    _, blocks = get_orca_blocks(h2, efield=(-0.0015, 1e-4, 0))
    assert "%scf\n  EField -0.0015, 0.0001, 0\nend" in blocks


@pytest.mark.parametrize(
    "bad", [(0.0, 0.001), (0.0, 0.0, 0.0, 0.001), (0.0, float("nan"), 0.0)]
)
def test_efield_rejects_malformed_fields(bad):
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    with pytest.raises(ValueError, match="efield"):
        get_orca_blocks(h2, efield=bad)


def test_read_efield_returns_the_written_field(tmp_path):
    from oact_utilities.core.orca.calc import read_efield

    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    _, blocks = get_orca_blocks(h2, efield=(0.0, -1.5e-3, 2e-3))
    inp = tmp_path / "orca.inp"
    inp.write_text("! wB97M-V\n" + "\n".join(blocks) + "\n*xyz 0 1\n*\n")
    assert read_efield(inp) == (0.0, -0.0015, 0.002)


def test_read_efield_is_none_without_a_field(tmp_path):
    from oact_utilities.core.orca.calc import read_efield

    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    _, blocks = get_orca_blocks(h2)
    inp = tmp_path / "orca.inp"
    inp.write_text("! wB97M-V\n" + "\n".join(blocks) + "\n")
    assert read_efield(inp) is None
    assert read_efield(tmp_path / "missing.inp") is None


def test_read_efield_accepts_hand_written_lines(tmp_path):
    from oact_utilities.core.orca.calc import read_efield

    inp = tmp_path / "orca.inp"
    inp.write_text("%scf\n  efield 0.0 0.0 2.0e-3  # a.u.\nend\n")
    assert read_efield(inp) == (0.0, 0.0, 0.002)


def test_efield_not_available_with_pm3():
    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    with pytest.raises(ValueError, match="pm3"):
        get_orca_blocks(h2, simple_input="pm3", efield=(0.0, 0.0, 0.002))


# ---------------------------------------------------------------------------
# PM3 template
# ---------------------------------------------------------------------------


class TestPm3Template:
    def test_pm3_and_engrad_in_simple(self):
        """PM3 and EnGrad must appear in the simple input string."""
        simple, _ = get_orca_blocks(_make_water(), mult=1, charge=0, simple_input="pm3")
        assert "PM3" in simple
        assert "EnGrad" in simple

    def test_no_gaussian_basis_in_simple(self):
        """No Gaussian basis keyword should appear for PM3."""
        simple, _ = get_orca_blocks(_make_water(), mult=1, charge=0, simple_input="pm3")
        assert "def2" not in simple.lower()

    def test_no_basis_or_dft_blocks(self):
        """No %basis, NewGTO, %scf, %elprop, or %output blocks for PM3."""
        _, blocks = get_orca_blocks(_make_water(), mult=1, charge=0, simple_input="pm3")
        joined = " ".join(blocks).lower()
        assert "newgto" not in joined
        assert "%basis" not in joined
        assert "%scf" not in joined
        assert "%elprop" not in joined
        assert "%output" not in joined

    def test_pal_block_present(self):
        """The %pal nprocs block must still be present for PM3."""
        _, blocks = get_orca_blocks(_make_water(), mult=1, charge=0, simple_input="pm3")
        assert any("nprocs" in b for b in blocks)


# ---------------------------------------------------------------------------
# %maxcore memory sizing (per-process, optional clamp)
# ---------------------------------------------------------------------------


def _extract_maxcore(blocks: list[str]) -> int:
    """Pull the integer MB value from the '%maxcore N' block."""
    for b in blocks:
        if "maxcore" in b.lower():
            return int(b.lower().split("maxcore", 1)[1].strip())
    raise AssertionError("No %maxcore block found")


def _make_big_uranium_cluster() -> Atoms:
    """Synthetic large-basis system to push past the per-process floor."""
    # 150 U atoms -> nbasis ~15750 -> UKS fit ~32 GB total job memory.
    # Large enough that cores=1 and cores=16 land on opposite sides of the floor.
    n = 150
    positions = [(i * 3.0, 0.0, 0.0) for i in range(n)]
    return Atoms(f"U{n}", positions=positions)


class TestMaxcoreSizing:
    def test_maxcore_floor_small_system(self):
        """Tiny H2O with nprocs=16: per-process value hits the 1500 MB floor."""
        _, blocks = get_orca_blocks(_make_water(), mult=1, charge=0, cores=16)
        assert _extract_maxcore(blocks) == 1500

    def test_maxcore_scales_inverse_with_cores(self):
        """Per-process value should decrease (or stay at floor) as cores grow."""
        atoms = _make_big_uranium_cluster()
        v1 = _extract_maxcore(get_orca_blocks(atoms, mult=2, charge=0, cores=1)[1])
        v16 = _extract_maxcore(get_orca_blocks(atoms, mult=2, charge=0, cores=16)[1])
        assert v1 > v16
        # Per-rank floor must still hold on the high-cores side.
        assert v16 >= 1500

    def test_maxcore_clamp_floor_wins_when_tight(self):
        """Aggressive budget below floor*cores still returns floor per process."""
        _, blocks = get_orca_blocks(
            _make_water(), mult=1, charge=0, cores=16, mem_per_job_mb=8000
        )
        # 0.85 * 8000 / 16 = 425 -> floor (1500) wins
        assert _extract_maxcore(blocks) == 1500

    def test_maxcore_clamp_actually_bites_on_large_system(self):
        """Clamp must reduce %maxcore vs. unclamped for a large UKS system."""
        atoms = _make_big_uranium_cluster()
        unclamped = _extract_maxcore(
            get_orca_blocks(atoms, mult=2, charge=0, cores=4)[1]
        )
        clamped = _extract_maxcore(
            get_orca_blocks(atoms, mult=2, charge=0, cores=4, mem_per_job_mb=20000)[1]
        )
        # 0.85 * 20000 / 4 = 4250 MB cap per proc
        assert clamped < unclamped
        assert clamped <= 4250

    def test_get_mem_estimate_direct_floor(self):
        """get_mem_estimate respects the per-process floor for tiny systems."""
        assert get_mem_estimate(_make_water(), mult=1, cores=16) == 1500

    def test_get_mem_estimate_direct_clamp(self):
        """Clamp passes through get_mem_estimate's per-process division."""
        atoms = _make_big_uranium_cluster()
        # 0.85 * 16000 / 8 = 1700 per proc cap, above floor of 1500
        per_proc = get_mem_estimate(
            atoms, mult=2, has_actinides=True, cores=8, mem_per_job_mb=16000
        )
        assert per_proc <= 1700
        assert per_proc >= 1500
