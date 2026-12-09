"""Allocate a computational budget to the models (``eval-estimator``)."""

from __future__ import annotations

import argparse

import h5py

from .. import mfmc_core
from ..algo_input import attr_array, check_input_file, models_by_rho


def evaluate_estimator(args: argparse.Namespace) -> int:
    """
    Compute the optimal number of evaluations per model.

    The models are ordered by decreasing squared correlation. The allocation is
    :func:`mfwater.mfmc_core.allocate` (SI Algorithm 4) and the control-variate
    coefficients are :func:`mfwater.mfmc_core.control_variates`, both with standard
    deviations and correlations in the **same** order. Everything is computed before the
    file is changed, so a failing run leaves it untouched.

    The calibration results are kept with the suffix ``_initial`` (attributes
    ``mean_initial``, ``std_initial``, ``n_evals_initial``, ``computation_time_initial``
    and the datasets ``diffusion_coeff_initial``, ``lj_params_initial``, ``seeds_initial``,
    ``charges_initial``), and the originals are removed, because the next step
    (``chemmodel-prep`` for the performance phase) samples new parameters and
    evaluations. The attributes ``n_evals`` (optimal number) and ``alpha`` replace them.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments. ``args.budget`` is the computational budget in the unit
        of the model costs (core-seconds). The input file is updated in place.

    Returns
    -------
    int
        Exit code, ``0`` for success.

    Notes
    -----
    The step writes the root attribute ``last_algo`` (``"eval-estimator"``) and the
    attribute ``models/budget`` (core-seconds). In every model group it writes ``alpha``
    and the new ``n_evals``, and renames ``n_evals``, ``mean``, ``std``,
    ``computation_time`` and ``diffusion_coeff`` to the ``_initial`` names listed above
    (``computation_time`` stays in place as well, and ``correlation`` and
    ``n_molecules`` are unchanged). In the ``models`` group ``lj_params``, ``seeds`` and
    ``charges`` are renamed to ``lj_params_initial``, ``seeds_initial`` and
    ``charges_initial``.

    Because of the renaming, the step cannot be repeated on the same input file. After
    it, ``chemmodel-prep`` and ``chemmodel-post`` must be run again (with a new
    ``--models-dir``) for the optimal numbers of evaluations.

    Examples
    --------
    ``mfwater -a eval-estimator -i selected_models.hdf5 --budget 1000000`` prints, for
    example::

        Estimated optimal number of evaluations:
        Model        Mols  Evals(init.)   Mean(init.)    Std(init.)   Evals(opt.)
        -------------------------------------------------------------------------
        model_1      1024          1000   2281.568604    666.583191             7
        model_2        64          1000   1900.939941    575.116638            36
        model_3        32          1000   1772.538452    507.623077           278

    Raises
    ------
    ValueError
        If the budget is too low to evaluate the high-fidelity model at least once.
    """
    check_input_file(args.input, args.algorithm)

    with h5py.File(args.input, "r+") as f:
        models = f["models"]

        # order by rho: the allocation and alpha are only correct in this order
        ordered_models = models_by_rho(models)
        weights = attr_array(ordered_models, "computation_time")
        rho = attr_array(ordered_models, "correlation")
        std = attr_array(ordered_models, "std")

        evaluations, _ = mfmc_core.allocate(rho, weights, float(args.budget))
        alpha = mfmc_core.control_variates(rho, std)

        models.attrs["budget"] = args.budget

        # The performance phase draws fresh samples under the original names, so the
        # calibration samples are kept under a new name.
        if "lj_params" in models:
            models["lj_params_initial"] = models["lj_params"]
            del models["lj_params"]
        if "seeds" in models:
            models["seeds_initial"] = models["seeds"]
            del models["seeds"]
        if "charges" in models:
            models["charges_initial"] = models["charges"]
            del models["charges"]

        for k, (_, mod) in enumerate(ordered_models):
            # keep the calibration mean, std, diffusion_coeff and cost to compare later
            mod.attrs["mean_initial"] = mod.attrs["mean"]
            mod.attrs["std_initial"] = mod.attrs["std"]
            mod.attrs["n_evals_initial"] = mod.attrs["n_evals"]
            mod.attrs["computation_time_initial"] = mod.attrs["computation_time"]
            mod["diffusion_coeff_initial"] = mod["diffusion_coeff"]

            # the performance phase writes new values of these under the original names
            del mod.attrs["mean"]
            del mod.attrs["std"]
            del mod["diffusion_coeff"]

            mod.attrs["n_evals"] = int(evaluations[k])
            mod.attrs["alpha"] = alpha[k]

        print("Estimated optimal number of evaluations:")
        print(
            f"{'Model':<8}  {'Mols':>7}  {'Evals(init.)':>12}  {'Mean(init.)':>12}  {'Std(init.)':>12}  {'Evals(opt.)':>12}"
        )
        print("-" * 73)
        for name, mod in ordered_models:
            print(
                f"{name:<8}  {mod.attrs['n_molecules']:7d}  {mod.attrs['n_evals_initial']:12d}  {mod.attrs['mean_initial']:12.6f}  {mod.attrs['std_initial']:12.6f}  {mod.attrs['n_evals']:12d}"
            )

        f.attrs["last_algo"] = args.algorithm

    return 0
