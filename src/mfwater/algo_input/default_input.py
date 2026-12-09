"""
Build and validate the HDF5 input file of the legacy paper-I algorithms.

The file holds one group ``models`` with one subgroup ``model_k`` per model. Each
algorithm of the chain (``build``, ``chemmodel-prep``, ``chemmodel-post``, ``mfmc-prep``,
``model-select``, ``eval-estimator``, ``mfmc``) adds datasets and attributes, and stores
its name in the root attribute ``last_algo``. :func:`check_input_file` guards each step by
checking that the previous step has run and that its results are present.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TypedDict

import h5py


def build_default_input(args: argparse.Namespace) -> int:
    """
    Create an input file for the MF-Water program with default values.

    If the output file already exists, the user is asked whether to overwrite it, but
    only in an interactive session. Without a terminal (batch job, pipe, test) the
    function refuses instead of waiting for an answer that never comes. With
    ``--overwrite`` (``args.overwrite``) an existing file is replaced without asking.
    This is an explicit exception that is only available for this *input* file of the
    workflow; result files are never overwritten.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments. ``args.output`` is the file to create, ``args.n_models``
        the number of models, ``args.n_molecules`` and ``args.n_evals`` the molecules and
        evaluations per model (single value or list). If ``n_molecules`` is ``None``,
        the defaults are powers of two from ``2**(n_models + 4)`` down to ``2**5``
        molecules; if ``n_evals`` is ``None``, 100 evaluations per model. The values
        are normalized to lists in place on ``args``.

    Returns
    -------
    int
        Exit code, ``0`` for success.

    Notes
    -----
    The file written by this step contains (inspect it with ``h5dump -n 1 <file>``):

    - root attribute ``last_algo`` (name of the last executed algorithm, ``"build"``
      here; later steps check it to decide whether they may run on the file),
    - group ``models`` with attribute ``n_models``,
    - groups ``models/model_k`` (k = 1 ... n_models) with attributes ``n_molecules`` and
      ``n_evals`` (molecules and evaluations of the model).

    A repeated run replaces the file only after confirmation or with ``--overwrite``,
    otherwise it is refused (see above). The suffix ``.hdf5`` is recommended for ``-o``.

    Examples
    --------
    ``mfwater -a build --models 3 --molecules 128 64 32 --evals 50 50 50 -o input.hdf5``
    creates ``input.hdf5`` and prints::

        Input file 'input.hdf5' created with the following settings:
        Model        Mols         Evals
        -------------------------------
        model_1       128            50
        model_2        64            50
        model_3        32            50

    Raises
    ------
    RuntimeError
        If the output file exists and either the session is not interactive or the user
        declines to overwrite it.
    ValueError
        If the numbers of models, molecules or evaluations are inconsistent: the
        molecules must be strictly descending (model 1 is the high-fidelity model) and
        the evaluations non-decreasing.
    """
    # an existing file is only replaced on request: it may be the input of a later run
    if Path(args.output).is_file() and not getattr(args, "overwrite", False):
        # input() would block a batch job or fail with EOFError on a closed stdin
        if not sys.stdin.isatty():
            raise RuntimeError(
                f"File '{args.output}' already exists and the session is not "
                "interactive, refusing to overwrite it. Remove the file, choose "
                "another one with -o or pass --overwrite."
            )
        print(
            f"File '{args.output}' already exists. Do you want to overwrite it? (y/n)"
        )
        overwrite = input().strip().lower()
        if overwrite != "y":
            raise RuntimeError(
                f"Not overwriting existing file '{args.output}'. Exiting."
            )

    # defaults: halving system sizes, 100 evaluations each
    if args.n_molecules is None:
        args.n_molecules = [
            2 ** (args.n_models + 5 - i) for i in range(1, args.n_models + 1)
        ]
    if args.n_evals is None:
        args.n_evals = [100 for _ in range(args.n_models)]

    # molecules per model: right count, strictly descending
    if isinstance(args.n_molecules, int):
        args.n_molecules = [args.n_molecules]
    if len(args.n_molecules) != args.n_models:
        raise ValueError(
            f"Numbers of molecules ({len(args.n_molecules)}) does not match number of models ({args.n_models})."
        )
    # n_1 > n_2 > ... > n_n, so that model 1 is the largest (high-fidelity) system
    if args.n_molecules != sorted(args.n_molecules, reverse=True) or len(
        set(args.n_molecules)
    ) != len(args.n_molecules):
        raise ValueError(
            f"Numbers of molecules ({args.n_molecules}) is not ordered. Please provide a list of integers in descending order."
        )

    # evaluations per model: right count, 0 < m_1 <= m_2 <= ... <= m_n (the samples of
    # a model are a subset of those of the next coarser one, as the MFMC estimator needs)
    if isinstance(args.n_evals, int):
        args.n_evals = [args.n_evals]
    if len(args.n_evals) != args.n_models:
        raise ValueError(
            f"Numbers of evaluations ({len(args.n_evals)}) does not match number of models ({args.n_models})."
        )
    if args.n_evals != sorted(args.n_evals):
        raise ValueError(
            f"Numbers of evaluations ({args.n_evals}) is not ordered. Please provide a list of integers in ascending or equal order. The last model must have the highest number of evaluations."
        )

    with h5py.File(Path(args.output), "w") as f:
        models = f.create_group("models")
        models.attrs["n_models"] = args.n_models
        for i in range(1, models.attrs["n_models"] + 1):
            model = models.create_group(f"model_{i}")
            model.attrs["n_evals"] = args.n_evals[i - 1]
            model.attrs["n_molecules"] = args.n_molecules[i - 1]

        model_items = [
            (name, mod) for name, mod in models.items() if isinstance(mod, h5py.Group)
        ]

        print(f"Input file '{args.output}' created with the following settings:")
        print(f"{'Model':<8}  {'Mols':>7}  {'Evals':>12}")
        print("-" * 31)
        for name, mod in model_items:
            print(
                f"{name:<8}  {mod.attrs['n_molecules']:7d}  {mod.attrs['n_evals']:12d}"
            )

        f.attrs["last_algo"] = args.algorithm

    return 0


def check_input_file(
    input_file: str | Path | None, algo: str, models_dir: str | Path = "models"
) -> None:
    """
    Validate that the input file exists and matches algorithm requirements.

    For every algorithm a table lists which algorithms may have run before
    (``last_algo``), which groups and attributes the file must have, and which
    attributes and datasets each model group must have. These are checked: the
    ``last_algo`` attribute (skipped for files without it), the group ``models``, its
    attributes and, for every model group in it, the attributes and datasets. The
    ``datasets`` entries of the ``models`` group itself (for example ``lj_params`` and
    ``seeds``) are *not* checked: they document the expected content, and files of
    earlier paper versions legitimately lack them.

    Parameters
    ----------
    input_file : str | Path | None
        Path to the input file.
    algo : str
        Name of the algorithm to validate against: one of ``chemmodel-prep``,
        ``chemmodel-post``, ``mfmc-prep``, ``model-select``, ``eval-estimator`` or
        ``mfmc``.
    models_dir : str | Path, optional
        Directory of the MD evaluations, only checked for ``chemmodel-post``. Default
        ``"models"``.

    Raises
    ------
    ValueError
        If no input file is given.
    FileNotFoundError
        If the input file (or, for ``chemmodel-post``, the models directory) does not
        exist.
    RuntimeError
        If the last executed algorithm is incompatible with ``algo`` or required groups,
        attributes or datasets are missing.
    KeyError
        If ``algo`` is not one of the algorithms listed above.
    """
    if input_file is None:
        raise ValueError("No input file given.")
    elif Path(input_file).exists() is False:
        raise FileNotFoundError(f"Input file {input_file} does not exist.")

    if algo == "chemmodel-post" and not Path(models_dir).exists():
        raise FileNotFoundError(
            f"No models directory '{models_dir}' found. Run chemical_model_prep first."
        )

    class ModelInfo(TypedDict):
        """Helper class to define the model information."""

        attrs: list[str]
        datasets: list[str]

    class AlgoInput(TypedDict):
        """Helper class to define the algorithm input."""

        group: list[str]
        attrs: list[str]
        datasets: list[str]
        last_algo: list[str]
        models: ModelInfo

    # Requirements per algorithm. Not all entries are checked: the top-level
    # "datasets" (of the models group) document the expected content only, no code
    # reads them; "group", "attrs", "last_algo" and the entries of "models" are checked.
    req_attrs: dict[str, AlgoInput] = {
        "chemmodel-prep": {
            "group": ["models"],
            "attrs": ["n_models"],
            "datasets": [],  # created by chemmodel-prep itself
            "last_algo": ["build", "eval-estimator"],
            "models": {
                "attrs": ["n_evals", "n_molecules"],
                "datasets": [],
            },
        },
        "chemmodel-post": {
            "group": ["models"],
            "attrs": ["n_models"],
            "datasets": ["lj_params", "seeds"],
            "last_algo": ["chemmodel-prep", "chemmodel-post", "mfmc-prep"],
            "models": {"attrs": ["n_evals", "n_molecules"], "datasets": []},
        },
        # `mean` and `std` are computed by mfmc-prep, so they cannot be required
        "mfmc-prep": {
            "group": ["models"],
            "attrs": ["n_models"],
            "datasets": ["lj_params", "seeds"],
            "last_algo": ["chemmodel-post", "mfmc-prep"],
            "models": {
                "attrs": [
                    "n_evals",
                    "n_molecules",
                    "computation_time",
                ],
                "datasets": [
                    "diffusion_coeff",
                ],
            },
        },
        "model-select": {
            "group": ["models"],
            "attrs": ["n_models"],
            "datasets": ["lj_params", "seeds"],
            "last_algo": ["mfmc-prep"],
            "models": {
                "attrs": [
                    "n_evals",
                    "n_molecules",
                    "correlation",
                    "mean",
                    "std",
                    "computation_time",
                ],
                "datasets": [
                    "diffusion_coeff",
                ],
            },
        },
        "eval-estimator": {
            "group": ["models"],
            "attrs": ["n_models"],
            "datasets": ["lj_params", "seeds"],
            "last_algo": ["model-select"],
            "models": {
                "attrs": [
                    "n_evals",
                    "n_molecules",
                    "correlation",
                    "mean",
                    "std",
                    "computation_time",
                ],
                "datasets": [
                    "diffusion_coeff",
                ],
            },
        },
        # `mean` is not required: eval-estimator deletes it and mfmc writes it
        "mfmc": {
            "group": ["models"],
            "attrs": ["n_models", "budget"],
            "datasets": ["lj_params", "lj_params_initial", "seeds", "seeds_initial"],
            "last_algo": ["chemmodel-post", "mfmc"],
            "models": {
                "attrs": [
                    "alpha",
                    "n_evals",
                    "n_evals_initial",
                    "n_molecules",
                    "correlation",
                    "mean_initial",
                    "std_initial",
                    "computation_time",
                ],
                "datasets": [
                    "diffusion_coeff",
                    "diffusion_coeff_initial",
                ],
            },
        },
    }

    with h5py.File(input_file, "r") as f:
        if (
            "last_algo" in f.attrs
            and f.attrs["last_algo"] not in req_attrs[algo]["last_algo"]
        ):
            raise RuntimeError(
                f"Last executed algorithm '{f.attrs['last_algo']}' is not compatible with the current selected algorithm '{algo}'.\nPossible last executed algorithms are: {req_attrs[algo]['last_algo']}"
            )
        for group in req_attrs[algo]["group"]:
            if group not in f:
                raise RuntimeError(f"Group {group} not found in input file.")
        for attr in req_attrs[algo]["attrs"]:
            if attr not in f["models"].attrs:
                raise RuntimeError(f"Attribute {attr} not found in input file.")
        for model_name, model in f["models"].items():
            if not isinstance(model, h5py.Group):
                continue

            for attr in req_attrs[algo]["models"]["attrs"]:
                if attr not in model.attrs:
                    raise RuntimeError(
                        f"Attribute {attr} not found in input file for model {model_name}."
                    )
            for dataset in req_attrs[algo]["models"]["datasets"]:
                if dataset not in model:
                    raise RuntimeError(
                        f"Dataset {dataset} not found in input file for model {model_name}."
                    )
