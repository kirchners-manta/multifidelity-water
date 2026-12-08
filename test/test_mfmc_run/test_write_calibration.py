"""Test of ``write_calibration`` for a calibration without samples."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from mfwater.algo_mfmc_run.results import Calibration, write_calibration


def test_write_calibration_without_samples_is_refused(tmp_path: Path) -> None:
    """A calibration read from a file without samples cannot be written."""
    cal = Calibration(
        molecules=(64, 32),
        D=np.ones((2, 3)),
        w=np.ones(2),
        n_cost_excluded=np.zeros(2, dtype=np.int64),
        mean=np.ones(2),
        std=np.ones(2),
        rho=np.ones(2),
        samples=None,
        source="file old.hdf5",
    )
    with h5py.File(tmp_path / "calibration.hdf5", "w") as f:
        with pytest.raises(ValueError, match=r"file old\.hdf5.*has no samples"):
            write_calibration(f, cal)
        assert "models" not in f
