"""Model statistics of the legacy paper-I MFMC chain (``mfmc-prep``)."""

from __future__ import annotations

import argparse

import h5py
import numpy as np

from .. import mfmc_core
from ..algo_input import check_input_file, model_groups


def multifidelity_preparation(args: argparse.Namespace) -> int:
    """
    Compute mean, standard deviation and correlation of every model.

    The models are ordered by decreasing number of molecules (never by the h5py name
    order), so that the first model is the high-fidelity model. The statistics are
    computed by :func:`mfwater.mfmc_core.model_statistics` (SI Algorithm 2) and stored
    as the attributes ``mean``, ``std`` and ``correlation`` of the model groups, and
    printed as a table. The correlation of model ``i`` is the one with the
    high-fidelity model, so ``correlation`` of the first model is exactly 1.

    Parameters
    ----------
    args : argparse.Namespace
        The command line arguments. ``args.input`` is the HDF5 file; it is updated in
        place.

    Returns
    -------
    int
        Exit code, ``0`` for success.

    Notes
    -----
    The step adds the attributes ``models/model_k/mean``, ``std`` and ``correlation``
    (standard deviation and correlation with ``ddof = 0``, computed by
    :func:`mfwater.mfmc_core.model_statistics`) and sets the root attribute ``last_algo``
    to ``"mfmc-prep"``. Datasets and all other attributes stay unchanged. The step can
    be repeated on the same input file: it overwrites the existing attributes.

    Examples
    --------
    ``mfwater -a mfmc-prep -i big.hdf5`` on a file with six models prints, for
    example::

        MFMC preparation:
        Model        Mols         Evals          Mean           Std   Correlation
        -------------------------------------------------------------------------
        model_1      1024          1000   2281.568604    666.583191      1.000000
        model_2       512          1000   2217.837891    648.927795      0.995251
        model_3       256          1000   2133.094727    624.330750      0.992927
        model_4       128          1000   2036.662231    601.401062      0.986987
        model_5        64          1000   1900.939941    575.116638      0.981722
        model_6        32          1000   1772.538452    507.623077      0.964130

    Raises
    ------
    ValueError
        If the models do not all have the same number of evaluations, or a diffusion
        coefficient is not finite.
    RuntimeError
        If the input file lacks a required group, attribute or dataset, or ``last_algo``
        does not allow ``mfmc-prep``.
    """
    check_input_file(args.input, args.algorithm)

    with h5py.File(args.input, "r+") as f:
        model_items = model_groups(f["models"])

        # The correlation needs sample j of every model to belong to the same
        # parameters and seeds, so every model needs the same number of samples.
        # Uneven numbers (n_i >= n_hf) could be supported in the future.
        n_eval = model_items[0][1].attrs["n_evals"]
        for _, mod in model_items:
            if mod.attrs["n_evals"] != n_eval:
                raise ValueError(
                    "To compute the correlation we need the same number of samples from each model!"
                )

        # float32 in the paper-I files; the statistics are computed in float64
        diffs = np.array(
            [mod["diffusion_coeff"][:] for _, mod in model_items], dtype=np.float64
        )
        # A NaN (e.g. from a failed msdiff fit) would give a NaN correlation, and model
        # selection would then drop that model silently.
        if not np.all(np.isfinite(diffs)):
            raise ValueError("The diffusion coefficients contain non-finite values.")
        mean, std, rho = mfmc_core.model_statistics(diffs)

        # compute everything first, write afterwards: a failure leaves the file intact
        for k, (_, mod) in enumerate(model_items):
            mod.attrs["mean"] = mean[k]
            mod.attrs["std"] = std[k]
            mod.attrs["correlation"] = rho[k]

        print("MFMC preparation:")
        print(
            f"{'Model':<8}  {'Mols':>7}  {'Evals':>12}  {'Mean':>12}  {'Std':>12}  {'Correlation':>12}"
        )
        print("-" * 73)
        for name, mod in model_items:
            print(
                f"{name:<8}  {mod.attrs['n_molecules']:7d}  {mod.attrs['n_evals']:12d}  {mod.attrs['mean']:12.6f}  {mod.attrs['std']:12.6f}  {mod.attrs['correlation']:12.6f}"
            )

        f.attrs["last_algo"] = args.algorithm

    return 0
