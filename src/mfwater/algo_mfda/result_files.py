"""Result files of an MFDA run: one HDF5 file per chain and the summary file.

Technical side. The sampling algorithm (:mod:`.engine`) returns its result in
memory; this module defines how it is stored on disk and read back. Existing
files are never overwritten.

``chain_{c:03d}.hdf5`` (:func:`write_results`) holds the samples and proposals
of every level after the burn-in and the estimator of chain ``c``. The summary
file (:func:`write_summary`) holds the estimators of all chains, their mean
and their standard deviation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from .engine import ChainResult, MFDAConfig


def write_results(
    path: str | Path,
    result: ChainResult,
    config: MFDAConfig,
    args: dict[str, Any],
) -> None:
    """Write a chain result to a new HDF5 file.

    Datasets: ``samples_level{i}`` (row ``i`` of ``X``, shape ``(K_i, 3)``) for
    every level ``i``, ``proposals_level{i}`` (row ``i`` of ``X'``) for every
    level except the coarsest, ``estimator`` and ``contributions`` (one row
    per level).

    Only ``samples_level1`` is a chain that targets a posterior, the one of
    level 1. The rows of the levels ``i >= 2`` consist of subchains that
    restart from the current sample of the finer level, so in general they are
    not samples of the posterior of level ``i``, and the rows of
    ``contributions`` are not corrections between two levels. Only their sum,
    ``estimator``, has a meaning (see :class:`.engine.ChainResult`).

    Attributes ``n_burnin`` (``B``), ``chain_length`` (``M_1``, fine-level steps
    kept) and ``n_steps_total`` (``B + M_1``, fine-level steps run) record the
    chain length; the stored lists contain only post-burn-in entries. The
    other attributes are ``seed``, ``args`` (JSON), ``molecules``,
    ``subchain_lengths``, ``likelihood_widths``, ``fs_corrections``,
    ``replicas`` and ``free_mask``.

    Parameters
    ----------
    path : str or Path
        Output file; must not exist.
    result : ChainResult
        The chain result.
    config : MFDAConfig
        Algorithm settings (stored as attributes).
    args : dict
        Settings of the run, stored as JSON in the attribute ``args`` (the
        manifest settings and the chain index).

    Raises
    ------
    FileExistsError
        If ``path`` already exists (existing output is never overwritten).
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output file {path} exists, refusing to overwrite.")

    # mode "x" fails if the file exists, as a second guard against overwriting
    with h5py.File(path, "x") as f:
        for i, s in enumerate(result.samples, start=1):
            f.create_dataset(f"samples_level{i}", data=s)
        for i, p in enumerate(result.proposals, start=1):
            if i < config.n_levels:
                f.create_dataset(f"proposals_level{i}", data=p)
        f.create_dataset("estimator", data=result.estimator)
        f.create_dataset("contributions", data=np.array(result.contributions))
        # the entropy of a SeedSequence exceeds 64 bit, so it is stored as text
        f.attrs["seed"] = str(result.seed)
        f.attrs["args"] = json.dumps(args, default=str)
        f.attrs["n_burnin"] = result.n_burnin
        f.attrs["chain_length"] = config.chain_length
        f.attrs["n_steps_total"] = config.n_burnin + config.chain_length
        f.attrs["molecules"] = np.array(config.molecules)
        f.attrs["subchain_lengths"] = np.array(config.subchain_lengths)
        f.attrs["likelihood_widths"] = np.array(config.likelihood_widths)
        f.attrs["fs_corrections"] = np.array(config.fs_corrections)
        f.attrs["replicas"] = np.array(config.replicas)
        f.attrs["free_mask"] = config.free_mask


def load_finished_chain(path: Path, chain: int) -> dict[str, Any]:
    """Read the estimator of a chain finished in an earlier invocation.

    Parameters
    ----------
    path : Path
        ``chain_{c:03d}.hdf5``.
    chain : int
        Chain index.

    Returns
    -------
    dict
        ``chain``, ``estimator`` (list), ``n_hits`` and ``n_computed``, the
        keys of a chain that ran in this invocation
        (``run_manager._run_one_chain``). The two evaluation counters are zero,
        because the chain was not run again.
    """
    with h5py.File(path, "r") as f:
        est = np.asarray(f["estimator"]).tolist()
    return {"chain": chain, "estimator": est, "n_hits": 0, "n_computed": 0}


def write_summary(
    path: Path, results: Sequence[dict[str, Any]], settings: dict[str, Any]
) -> npt.NDArray[np.float64]:
    """Write the combined summary file and return the combined estimator.

    Datasets: ``estimators`` (one row per chain), ``estimator`` (their mean)
    and ``estimator_std_between_chains`` (their standard deviation with
    ``ddof=1``, NaN for a single chain). Attributes: ``settings`` (the
    manifest settings as JSON), ``seed`` and ``chain_files``.

    Parameters
    ----------
    path : Path
        Summary file; must not exist.
    results : Sequence[dict]
        Chain results from ``run_manager.run_chains``.
    settings : dict
        Manifest settings.

    Returns
    -------
    np.ndarray
        Combined estimator, the mean over chains.

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    """
    if path.exists():
        raise FileExistsError(f"Summary file {path} exists, refusing to overwrite.")
    estimators = np.array([r["estimator"] for r in results])
    combined = estimators.mean(axis=0)
    # between-chain standard deviation needs at least two chains
    spread = (
        estimators.std(axis=0, ddof=1)
        if len(estimators) > 1
        else np.full(estimators.shape[1], np.nan)
    )
    with h5py.File(path, "x") as f:
        f.create_dataset("estimators", data=estimators)
        f.create_dataset("estimator", data=combined)
        f.create_dataset("estimator_std_between_chains", data=spread)
        f.attrs["settings"] = json.dumps(settings)
        f.attrs["seed"] = str(settings["seed"])
        f.attrs["chain_files"] = [f"chain_{r['chain']:03d}.hdf5" for r in results]
    return combined
