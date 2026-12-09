"""Command line entrypoint for MFWater."""

from __future__ import annotations

from collections.abc import Sequence

from ..algo_chemical_model import chemical_model_post, chemical_model_prep
from ..algo_eval_estim import evaluate_estimator
from ..algo_input import build_default_input
from ..algo_mfda import markov_chain_eval, mfda_jobscript, mfda_ncpu, mfda_smoke
from ..algo_mfmc import multifidelity_monte_carlo
from ..algo_mfmc_preparation import multifidelity_preparation
from ..algo_mfmc_run import mfmc_jobscript, mfmc_run
from ..algo_model_selection import select_optimal_models
from ..argparser import parse_args, parser


def console_entry_point(argv: Sequence[str] | None = None) -> int:
    """Dispatch the selected MFWater algorithm from command line arguments.

    The arguments are parsed (including an optional ``-c`` configuration file) and the
    function of the algorithm given by ``-a`` is called. Each algorithm function takes
    the parsed namespace and returns an exit code.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        The command line arguments, by default ``None`` (``sys.argv[1:]``).

    Returns
    -------
    int
        Exit code of the algorithm, ``0`` for success.

    Raises
    ------
    SystemExit
        If the command line is invalid (raised by argparse).
    ValueError
        If ``-a`` is not given or names an unknown algorithm.
    """
    args = parse_args(parser(), argv)

    if args.algorithm == "mfmc-run":
        return mfmc_run(args)
    elif args.algorithm == "mfmc-jobscript":
        return mfmc_jobscript(args)
    elif args.algorithm == "build":
        return build_default_input(args)
    elif args.algorithm == "chemmodel-prep":
        return chemical_model_prep(args)
    elif args.algorithm == "chemmodel-post":
        return chemical_model_post(args)
    elif args.algorithm == "mfmc-prep":
        return multifidelity_preparation(args)
    elif args.algorithm == "model-select":
        return select_optimal_models(args)
    elif args.algorithm == "eval-estimator":
        return evaluate_estimator(args)
    elif args.algorithm == "mfmc":
        return multifidelity_monte_carlo(args)
    elif args.algorithm == "markov-chain":
        return markov_chain_eval(args)
    elif args.algorithm == "mfda-jobscript":
        return mfda_jobscript(args)
    elif args.algorithm == "mfda-ncpu":
        return mfda_ncpu(args)
    elif args.algorithm == "mfda-smoke":
        return mfda_smoke(args)
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")  # pragma: no cover
