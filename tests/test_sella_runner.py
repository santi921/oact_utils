"""Tests for sella_runner.py - focus on step-0 pre-seeding from existing orca.engrad."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.units import Bohr

from oact_utilities.core.orca.sella_runner import _seed_matches

MINIMAL_ENGRAD = """\
#
# Number of atoms
#
 2
#
# The current total energy in Eh
#
   -1.234567890000
#
# The current gradient in Eh/bohr
#
       0.000000100000
       0.000000200000
       0.000123456789
      -0.000000100000
      -0.000000200000
      -0.000123456789
#
# The atomic numbers and current coordinates in Bohr
#
   1     0.0000000    0.0000000   -0.7000000
   1     0.0000000    0.0000000    0.7000000
"""

SEED_POSITIONS = np.array([[0, 0, -0.7], [0, 0, 0.7]]) * Bohr

MINIMAL_ORCA_OUT = "ORCA TERMINATED NORMALLY\n"

MINIMAL_ORCA_INP = """\
! wB97M-V def2-TZVPD EnGrad
%pal nprocs 4 end
* xyz 0 1
H  0.0  0.0  0.0
H  0.0  0.0  0.74
*
"""


def _write_orca_inp(job_dir: Path) -> None:
    (job_dir / "orca.inp").write_text(MINIMAL_ORCA_INP)


def _write_seed_files(job_dir: Path) -> None:
    (job_dir / "orca.engrad").write_text(MINIMAL_ENGRAD)
    (job_dir / "orca.out").write_text(MINIMAL_ORCA_OUT)


def _make_mock_atoms():
    atoms = MagicMock()
    atoms.copy.return_value = MagicMock()
    atoms.get_atomic_numbers.return_value = np.array([1, 1])
    atoms.get_positions.return_value = SEED_POSITIONS
    atoms.get_forces.return_value = np.zeros((2, 3))
    return atoms


def _run_with_mocks(job_dir: Path):
    """Run run_sella_optimization with all external dependencies mocked."""
    fake_results = {"energy": -1.234567890000, "forces": np.zeros((2, 3))}

    mock_atoms = _make_mock_atoms()
    mock_calc = MagicMock()
    mock_calc.template.read_results.return_value = fake_results
    mock_opt = MagicMock()
    mock_opt.nsteps = 3
    mock_opt.run.return_value = True

    with (
        patch(
            "oact_utilities.core.orca.sella_runner.read_geom_from_inp_file",
            return_value=mock_atoms,
        ),
        patch("ase.calculators.orca.ORCA", return_value=mock_calc),
        patch("ase.calculators.orca.OrcaProfile"),
        patch("sella.Sella", return_value=mock_opt),
        patch("ase.io.write"),
    ):
        from oact_utilities.core.orca.sella_runner import run_sella_optimization

        run_sella_optimization(
            job_dir=str(job_dir),
            charge=0,
            mult=1,
            orcasimpleinput="! wB97M-V def2-TZVPD EnGrad",
            orcablocks="%pal nprocs 4 end",
        )

    return mock_calc, mock_opt


class TestSellaRunnerPreseed:
    def test_preseed_called_when_engrad_and_out_exist(self, tmp_path):
        """read_results is called to pre-seed the calc when engrad+out are present."""
        _write_orca_inp(tmp_path)
        _write_seed_files(tmp_path)

        mock_calc, _ = _run_with_mocks(tmp_path)

        mock_calc.template.read_results.assert_called_once_with(tmp_path)

    def test_preseed_sets_calc_atoms(self, tmp_path):
        """calc.atoms is set to atoms.copy() when pre-seeding."""
        _write_orca_inp(tmp_path)
        _write_seed_files(tmp_path)

        mock_calc, _ = _run_with_mocks(tmp_path)

        assert mock_calc.atoms is not None

    def test_no_preseed_when_engrad_absent(self, tmp_path):
        """read_results is NOT called when orca.engrad is missing."""
        _write_orca_inp(tmp_path)

        mock_calc, _ = _run_with_mocks(tmp_path)

        mock_calc.template.read_results.assert_not_called()

    def test_no_preseed_when_out_absent(self, tmp_path):
        """read_results is NOT called when orca.out is missing (engrad alone not enough)."""
        _write_orca_inp(tmp_path)
        (tmp_path / "orca.engrad").write_text(MINIMAL_ENGRAD)

        mock_calc, _ = _run_with_mocks(tmp_path)

        mock_calc.template.read_results.assert_not_called()

    def test_preseed_failure_is_non_fatal(self, tmp_path):
        """If read_results raises, optimization continues without pre-seeding."""
        _write_orca_inp(tmp_path)
        _write_seed_files(tmp_path)

        mock_atoms = _make_mock_atoms()
        mock_calc = MagicMock()
        mock_calc.template.read_results.side_effect = ValueError("parse error")
        mock_opt = MagicMock()
        mock_opt.nsteps = 1
        mock_opt.run.return_value = True

        with (
            patch(
                "oact_utilities.core.orca.sella_runner.read_geom_from_inp_file",
                return_value=mock_atoms,
            ),
            patch("ase.calculators.orca.ORCA", return_value=mock_calc),
            patch("ase.calculators.orca.OrcaProfile"),
            patch("sella.Sella", return_value=mock_opt),
            patch("ase.io.write"),
        ):
            from oact_utilities.core.orca.sella_runner import run_sella_optimization

            run_sella_optimization(
                job_dir=str(tmp_path),
                charge=0,
                mult=1,
                orcasimpleinput="! wB97M-V def2-TZVPD EnGrad",
                orcablocks="%pal nprocs 4 end",
            )

        mock_opt.run.assert_called_once()


@pytest.mark.parametrize(
    ("symbols", "shift", "out", "expected"),
    [
        ("H2", 0.0, MINIMAL_ORCA_OUT, True),
        ("H2", 1e-5, MINIMAL_ORCA_OUT, True),
        ("H2", 0.05, MINIMAL_ORCA_OUT, False),
        ("HO", 0.0, MINIMAL_ORCA_OUT, False),
        ("H3", 0.0, MINIMAL_ORCA_OUT, False),
        ("H2", 0.0, "aborting the run\n", False),
    ],
)
def test_seed_only_used_for_same_finished_geometry(
    tmp_path: Path, symbols: str, shift: float, out: str, expected: bool
) -> None:
    _write_seed_files(tmp_path)
    (tmp_path / "orca.out").write_text(out)
    atoms = Atoms(symbols)
    atoms.positions[:2] = SEED_POSITIONS
    atoms.positions[1, 2] += shift
    result = _seed_matches(tmp_path / "orca.engrad", tmp_path / "orca.out", atoms)
    assert result is expected


def test_stale_sella_status_removed_before_run(tmp_path: Path) -> None:
    _write_orca_inp(tmp_path)
    status = tmp_path / "sella_status.txt"
    status.write_text("status: CONVERGED\nsteps: 99\nfinal_fmax: 0.01\n")
    with patch("sella.Sella", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            from oact_utilities.core.orca.sella_runner import run_sella_optimization

            run_sella_optimization(tmp_path, 0, 1, "! PM3 EnGrad", "")
    assert not status.exists()
