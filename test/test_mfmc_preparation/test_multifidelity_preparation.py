"""
Test the multifidelity Monte Carlo preparation functionality.
"""

from __future__ import annotations

import os
import shutil
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import h5py
import numpy as np
import pytest

from mfwater import multifidelity_preparation, parser

data_dir = Path(__file__).parent / "data"


def test_mfmc_prep_fail_evaluations(tmp_path: Path) -> None:
    """Test multifidelity Monte Carlo preparation with evaluations that are unequal across models.

    Parameters
    ----------
    tmp_path : Path
        Temporary path for the test
    """

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        # copy the input file to the temporary path
        shutil.copy(data_dir / "test_mfmc-prep_fail_nevals.hdf5", tmp_path)
        test_file = tmp_path / "test_mfmc-prep_fail_nevals.hdf5"
        os.chdir(tmp_path)

        # run the multifidelity Monte Carlo preparation
        with pytest.raises(ValueError):
            multifidelity_preparation(
                parser().parse_args(["-a", "mfmc-prep", "-i", f"{test_file}"])
            )


def test_mfmc_prep_fail_non_finite(tmp_path: Path) -> None:
    """A NaN diffusion coefficient is rejected before the statistics are computed.

    Parameters
    ----------
    tmp_path : Path
        Temporary path for the test
    """
    path = tmp_path / "nan.hdf5"
    rng = np.random.default_rng(5)
    with h5py.File(path, "w") as f:
        models = f.create_group("models")
        models.attrs["n_models"] = 2
        for k in range(2):
            g = models.create_group(f"model_{k + 1}")
            g.attrs["n_molecules"] = 512 // 2**k
            g.attrs["n_evals"] = 4
            g.attrs["computation_time"] = 100.0 / 2**k
            d = rng.normal(2000.0, 100.0, size=4)
            if k == 1:
                d[2] = np.nan
            g.create_dataset("diffusion_coeff", data=d)
        f.attrs["last_algo"] = "chemmodel-post"

    with pytest.raises(ValueError, match="non-finite"):
        multifidelity_preparation(
            parser().parse_args(["-a", "mfmc-prep", "-i", f"{path}"])
        )
