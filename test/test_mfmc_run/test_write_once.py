"""Tests that the write helpers of ``results`` leave no temporary file on errors."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from mfwater.algo_mfmc_run.results import (
    write_hdf5_once,
    write_json_once,
)


def test_write_hdf5_once_leaves_no_temporary_file_on_writer_error(
    tmp_path: Path,
) -> None:
    """An exception in the writer propagates and leaves no temporary file."""

    def failing_writer(f: h5py.File) -> None:
        f.create_dataset("x", data=np.arange(3))
        raise OSError("simulated write error")

    with pytest.raises(OSError, match="simulated write error"):
        write_hdf5_once(tmp_path / "a.hdf5", failing_writer)
    assert list(tmp_path.iterdir()) == []


def test_write_json_once_leaves_no_temporary_file_on_error(tmp_path: Path) -> None:
    """Data that cannot be serialized leave no temporary file."""
    with pytest.raises(TypeError):
        write_json_once(tmp_path / "s.json", {"a": object()})
    assert list(tmp_path.iterdir()) == []
