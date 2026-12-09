"""
Command line parser utilities for MFWater.

This module defines the ``mfwater`` command line (:func:`parser`), the validators and
bound-checking actions for its options, and :func:`parse_args`, which merges an optional
TOML configuration file (``-c``) into the command line.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import Any

from .. import __version__


def is_file(path: str | Path) -> str | Path:
    """Check whether a path points to an existing file.

    Parameters
    ----------
    path : str | Path
        Path to validate.

    Returns
    -------
    str | Path
        The original path if it exists and is not a directory.

    Raises
    ------
    argparse.ArgumentTypeError
        If the path does not exist or is a directory.
    """
    p = Path(path)

    if p.is_dir():
        raise argparse.ArgumentTypeError(
            f"Cannot open '{path}': Is a directory.",
        )

    if p.is_file() is False:
        raise argparse.ArgumentTypeError(
            f"Cannot open '{path}': No such file.",
        )

    return path


def is_dir(path: str | Path) -> str | Path:
    """Check whether a path points to an existing directory.

    Parameters
    ----------
    path : str | Path
        Path to validate.

    Returns
    -------
    str | Path
        The original path if it exists and is a directory.

    Raises
    ------
    argparse.ArgumentTypeError
        If the path does not exist or is a file.
    """
    p = Path(path)

    if p.is_file():
        raise argparse.ArgumentTypeError(
            f"Cannot open '{path}': Is not a directory.",
        )

    if p.is_dir() is False:
        raise argparse.ArgumentTypeError(
            f"Cannot open '{path}': No such file or directory.",
        )

    return path


def _normalize_values(values: Any) -> list[Any]:
    """Normalize argparse action values to a list.

    Depending on ``nargs``, argparse passes a single value or a list. The
    bound-checking actions below treat both alike.

    Parameters
    ----------
    values : Any
        Value(s) as passed to ``argparse.Action.__call__``: ``None``, one string
        or number, or a sequence of them.

    Returns
    -------
    list[Any]
        ``[]`` for ``None``, a one-element list for a single string or number,
        otherwise the elements of ``values``.
    """
    if values is None:
        return []
    if isinstance(values, str):
        return [values]
    if isinstance(values, Real):
        return [values]
    return list(values)


def action_not_less_than(min_value: float = 0.0) -> type[argparse.Action]:
    """Create an argparse action that rejects values below a minimum.

    Parameters
    ----------
    min_value : float, optional
        Minimum accepted value, by default 0.0. The bound itself is accepted.

    Returns
    -------
    type[argparse.Action]
        Custom action class that enforces the lower bound. A single value is stored
        as a scalar, several values (``nargs="+"``) as a list.
    """

    class CustomActionLessThan(argparse.Action):
        """
        Custom action for limiting possible input values. Raise error if value is smaller than min_value.
        """

        def __call__(
            self,
            p: argparse.ArgumentParser,
            args: argparse.Namespace,
            values: Any,
            option_string: str | None = None,
        ) -> None:
            """Check the lower bound and store the value(s) in the namespace.

            Parameters
            ----------
            p : argparse.ArgumentParser
                Parser, used to report an invalid value.
            args : argparse.Namespace
                Namespace in which the value is stored under ``self.dest``.
            values : Any
                The converted command line value(s).
            option_string : str | None, optional
                Option as typed on the command line, used in the error message.

            Raises
            ------
            SystemExit
                Through ``p.error`` if a value is smaller than ``min_value``.
            """
            normalized_values = _normalize_values(values)

            if any(value < min_value for value in normalized_values):
                p.error(
                    f"Option '{option_string}' takes only values of at least {min_value}. {normalized_values} is not accepted."
                )

            if len(normalized_values) == 1:
                value: float | int | list[float | int] = normalized_values[0]
            else:
                value = normalized_values

            setattr(args, self.dest, value)

    return CustomActionLessThan


def action_not_more_than(max_value: float = 0.0) -> type[argparse.Action]:
    """Create an argparse action that rejects values above a maximum.

    Parameters
    ----------
    max_value : float, optional
        Maximum accepted value, by default 0.0. The bound itself is accepted.

    Returns
    -------
    type[argparse.Action]
        Custom action class that enforces the upper bound. A single value is stored
        as a scalar, several values (``nargs="+"``) as a list.
    """

    class CustomActionMoreThan(argparse.Action):
        """
        Custom action for limiting possible input values. Raise error if value is larger than max_value.
        """

        def __call__(
            self,
            p: argparse.ArgumentParser,
            args: argparse.Namespace,
            values: Any,
            option_string: str | None = None,
        ) -> None:
            """Check the upper bound and store the value(s) in the namespace.

            Parameters
            ----------
            p : argparse.ArgumentParser
                Parser, used to report an invalid value.
            args : argparse.Namespace
                Namespace in which the value is stored under ``self.dest``.
            values : Any
                The converted command line value(s).
            option_string : str | None, optional
                Option as typed on the command line, used in the error message.

            Raises
            ------
            SystemExit
                Through ``p.error`` if a value is larger than ``max_value``.
            """
            normalized_values = _normalize_values(values)

            if any(value > max_value for value in normalized_values):
                p.error(
                    f"Option '{option_string}' takes only values of at most {max_value}. {normalized_values} is not accepted."
                )

            if len(normalized_values) == 1:
                value: float | int | list[float | int] = normalized_values[0]
            else:
                value = normalized_values

            setattr(args, self.dest, value)

    return CustomActionMoreThan


def action_in_range(
    min_value: float = 0.0, max_value: float = 1.0
) -> type[argparse.Action]:
    """Create an argparse action that rejects values outside a range.

    Parameters
    ----------
    min_value : float, optional
        Minimum accepted value, by default 0.0.
    max_value : float, optional
        Maximum accepted value, by default 1.0.

    Returns
    -------
    type[argparse.Action]
        Custom action class that enforces the closed range ``[min_value, max_value]``.
        A single value is stored as a scalar, several values as a list.
    """

    class CustomActionInRange(argparse.Action):
        """
        Custom action for limiting possible input values in a range. Raise error if value is not in range [min_value, max_value].
        """

        def __call__(
            self,
            p: argparse.ArgumentParser,
            args: argparse.Namespace,
            values: Any,
            option_string: str | None = None,
        ) -> None:
            """Check the range and store the value(s) in the namespace.

            Parameters
            ----------
            p : argparse.ArgumentParser
                Parser, used to report an invalid value.
            args : argparse.Namespace
                Namespace in which the value is stored under ``self.dest``.
            values : Any
                The converted command line value(s).
            option_string : str | None, optional
                Option as typed on the command line, used in the error message.

            Raises
            ------
            SystemExit
                Through ``p.error`` if a value is outside ``[min_value, max_value]``.
            """
            normalized_values = _normalize_values(values)

            if any(
                value < min_value or value > max_value for value in normalized_values
            ):
                p.error(
                    f"Option '{option_string}' takes only values from {min_value} to {max_value}, both included. {normalized_values} is not accepted."
                )

            if len(normalized_values) == 1:
                value: float | int | list[float | int] = normalized_values[0]
            else:
                value = normalized_values

            setattr(args, self.dest, value)

    return CustomActionInRange


class Formatter(argparse.HelpFormatter):  # pragma: no cover
    """Help formatter that appends defaults and keeps help texts marked ``R|`` as is.

    A help string that starts with ``R|`` is not re-wrapped, so that its line breaks
    (``\\n``) survive. Every option help gets its default value appended.
    """

    def _get_help_string(self, action: argparse.Action) -> str | None:
        """Append default value information to the help string.

        Parameters
        ----------
        action : argparse.Action
            Command line option definition.

        Returns
        -------
        str | None
            Help string with the default value appended when appropriate.
        """
        helper = action.help
        if (
            helper is not None
            and "%(default)" not in helper
            and action.default is not argparse.SUPPRESS
        ):
            defaulting_nargs = [argparse.OPTIONAL, argparse.ZERO_OR_MORE]

            if action.option_strings or action.nargs in defaulting_nargs:
                helper += "\n - default: %(default)s"
            # uncomment if type is needed to be shown in help message
            # if action.type:
            #     helper += "\n - type: %(type)s"

        return helper

    def _split_lines(self, text: str, width: int) -> list[str]:
        """Split help text while preserving raw-text blocks.

        Parameters
        ----------
        text : str
            Help message text.
        width : int
            Available line width.

        Returns
        -------
        list[str]
            Wrapped lines.
        """
        if text.startswith("R|"):
            return text[2:].splitlines()

        # pylint: disable=protected-access
        return argparse.HelpFormatter._split_lines(self, text, width)


#: Helper algorithms that may be named with ``-a`` together with the run TOML of the
#: run they belong to, whose ``algorithm`` key names the run algorithm (value). The
#: helper then runs instead of the run. ``mfda-smoke`` is not listed: it writes into
#: ``<workdir>/smoke`` of the run directory, which the run TOML defines.
HELPER_ALGORITHMS: dict[str, str] = {
    "mfda-jobscript": "markov-chain",
    "mfda-ncpu": "markov-chain",
    "mfmc-jobscript": "mfmc-run",
}

#: Choices of ``--forward-model``.
FORWARD_MODELS: list[str] = ["dummy", "md"]

#: Algorithms that run a forward model or prepare such a run (``mfda-jobscript`` checks
#: the settings of a ``markov-chain`` run before it writes the job script).
#: ``--forward-model`` has no default, because a forgotten
#: option would silently run the stand-in and produce numbers that look like results.
FORWARD_MODEL_ALGORITHMS: tuple[str, ...] = (
    "markov-chain",
    "mfmc-run",
    "mfda-smoke",
    "mfda-jobscript",
    "mfmc-jobscript",
)

#: Default ``--workdir`` of the algorithms that do not use ``DEFAULT_WORKDIR``.
WORKDIR_DEFAULTS: dict[str, str] = {"mfmc-run": ".", "mfmc-jobscript": "."}

#: Default ``--workdir`` of all other algorithms (``markov-chain`` and its helpers).
DEFAULT_WORKDIR = "./mfda_run"


def resolve_run_defaults(
    p: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    """Resolve the options of a run that depend on the algorithm.

    The algorithm must be given with ``-a`` or the ``algorithm`` key.
    ``--forward-model`` is required by the algorithms of `FORWARD_MODEL_ALGORITHMS`.
    ``--workdir`` defaults to `WORKDIR_DEFAULTS` or `DEFAULT_WORKDIR`. Both are
    resolved here, after the TOML file is merged, so that the manifest stores the
    resolved values.

    Parameters
    ----------
    p : argparse.ArgumentParser
        Parser, used to report the error like an invalid command line.
    args : argparse.Namespace
        Parsed arguments, changed in place.

    Returns
    -------
    argparse.Namespace
        ``args`` with ``workdir`` set.

    Raises
    ------
    SystemExit
        If no algorithm is given, or the algorithm needs ``--forward-model`` and it
        is neither on the command line nor in the configuration file.
    """
    if args.algorithm is None:
        p.error("no algorithm: give -a or the 'algorithm' key in the run TOML.")
    if args.algorithm in FORWARD_MODEL_ALGORITHMS and args.forward_model is None:
        p.error(
            f"'{args.algorithm}' needs --forward-model {{{','.join(FORWARD_MODELS)}}} "
            "(or forward-model in the configuration file). There is no default, "
            "because 'dummy' only returns stand-in numbers."
        )
    if args.workdir is None:
        args.workdir = WORKDIR_DEFAULTS.get(args.algorithm, DEFAULT_WORKDIR)
    return args


def parser(name: str = "mfwater", **kwargs: Any) -> argparse.ArgumentParser:
    """Create the MFWater command line parser.

    The parser knows the options of all algorithms (``-a``). Which options an
    algorithm uses is stated in their help texts; unused options are ignored.

    Parameters
    ----------
    name : str, optional
        Program name reported in help and version output, by default "mfwater".
    **kwargs : Any
        Additional keyword arguments forwarded to `argparse.ArgumentParser`.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser instance.
    """

    p = argparse.ArgumentParser(
        prog=name,
        description="Program to prepare and execute multifidelity water simulations.",
        epilog="Written by Tom Frömbgen, Allan Kuhn, Jürgen Dölz and Barbara Kirchner (University of Bonn, Germany).",
        formatter_class=lambda prog: Formatter(prog, max_help_position=60),
        add_help=False,
        **kwargs,
    )
    p.add_argument(
        "-h",
        "--help",
        action="help",
        default=argparse.SUPPRESS,
        help="R|Show this help message and exit.",
    )
    p.add_argument(
        "-a",
        type=str,
        choices=[
            "mfmc-run",
            "mfmc-jobscript",
            "build",
            "chemmodel-prep",
            "chemmodel-post",
            "mfmc-prep",
            "model-select",
            "eval-estimator",
            "mfmc",
            "markov-chain",
            "mfda-jobscript",
            "mfda-ncpu",
            "mfda-smoke",
        ],
        dest="algorithm",
        help="R|Which algorithm to execute.",
        default=None,
    )
    p.add_argument(
        "-c",
        "--config",
        type=is_file,
        dest="config",
        metavar="CONFIG_FILE",
        default=None,
        help="R|Configuration file in TOML format. Its keys are the option names (e.g. 'molecules = [1000, 500, 100]', 'orthoboxy = true'). Options in the file override those on the command line, except that '-a' must not contradict the 'algorithm' key. A flag set to false in the file does not switch off a flag given on the command line. The file wins on purpose, because it is the record of the run (a copy is stored in the --workdir of 'markov-chain' and 'mfmc-run').",
    )
    p.add_argument(
        "-i",
        type=is_file,
        dest="input",
        metavar="INPUT_FILE",
        default=None,
        help="R|Input file in HDF5 format.",
    )
    p.add_argument(
        "-o",
        type=str,
        dest="output",
        metavar="OUTPUT_FILE",
        default="default.hdf5",
        help="R|Output file in HDF5 format (suffix .hdf5 recommended).",
    )
    p.add_argument(
        "-p",
        "--params",
        type=str,
        dest="params",
        choices=["lj", "q", "lj-q"],
        default="lj",
        help="R|Which parameters to be perturbed in the simulations; the others stay at their OPC3 values.\n'lj' for Lennard-Jones parameters, 'q' for the oxygen partial charge (q_H = -q_O/2), 'lj-q' for both. Paper I never perturbs both at once.",
    )
    p.add_argument(
        "-z",
        "--orthoboxy",
        default=False,
        help="R|Whether to use tetragonal boxes (in OrthoBoXY shape, https://doi.org/10.1021/acs.jpcb.3c04492) for the models instead of cubic boxes (default). The TRAVIS and msdiff analyses must be adjusted to the non-cubic box.",
        action="store_true",
        dest="orthoboxy",
    )
    p.add_argument(
        "--models",
        type=int,
        dest="n_models",
        default=6,
        action=action_not_less_than(1),
        help="R|Number of models to be used. Ignored by markov-chain; the number of levels follows --molecules.",
    )
    p.add_argument(
        "--molecules",
        type=int,
        dest="n_molecules",
        default=None,
        action=action_not_less_than(1),
        help="R|Number of molecules per model. If more than 1 model, supply several values (space separated).",
        nargs="+",
    )
    p.add_argument(
        "--evals",
        type=int,
        dest="n_evals",
        default=None,
        action=action_not_less_than(1),
        help="R|Number of evaluations per model. If more than 1 model, supply several values (space separated).",
        nargs="+",
    )
    p.add_argument(
        "--budget",
        type=float,
        dest="budget",
        default=0,
        action=action_not_less_than(0),
        help="R|Computational budget required for the estimator, in core-seconds (the unit of the cost w of a model).",
    )
    p.add_argument(
        "--mcchainlength",
        type=int,
        dest="n_mc_chain_length",
        default=1000,
        action=action_not_less_than(1),
        help="R|Number of steps M_1 of the Markov chain on the finest level (level 1) that are kept after the burn-in. The chain runs B + M_1 steps in total (B = --mcburnin).",
    )
    p.add_argument(
        "--mcsubchainlength",
        type=int,
        dest="n_mc_subchain_lengths",
        default=[10],
        action=action_not_less_than(1),
        nargs="+",
        help="R|Fixed subchain lengths on the coarser levels 2..eta (space separated, len(--molecules) - 1 values).\nEvery step on level i runs a subchain of this fixed length on level i+1.\nA single value is used for all coarse levels (default: 10).",
    )
    p.add_argument(
        "--mcburnin",
        type=int,
        dest="n_mc_burnin",
        default=100,
        action=action_not_less_than(0),
        help="R|Number of burn-in steps B on the finest level, run in addition to --mcchainlength (M_1), so B + M_1 steps in total. All entries on all levels produced during the first B steps (including subchains) are discarded. B = 0 is allowed (warning).",
    )
    p.add_argument(
        "--likelihood-widths",
        type=float,
        dest="likelihood_widths",
        default=None,
        action=action_not_less_than(0),
        nargs="+",
        help="R|Only for 'markov-chain': width t_l added to the likelihood per level (not the MD noise itself), in 1e-9 m^2/s, level 1 (finest) first. One value per level (len(--molecules) values); 0 is allowed. Required, there is no default. The width is a setting of the sampler. The recommended choice is t_1 = 0 on the finest level and t_l equal to twice the standard deviation of the MD noise of one run on the coarse levels: 0, 0.17, 0.30 for N = 1024, 128, 32 molecules (MD noise 0.085 and 0.15 from 1 ns runs). The widths on the coarse levels change only the efficiency, not the posterior sampled on level 1. --replicas and --likelihood-widths are independent settings, and neither is derived from data.",
    )
    p.add_argument(
        "--fs-correction",
        type=str,
        dest="fs_correction",
        choices=["yeh-hummer", "none"],
        default=None,
        help="R|Only for 'markov-chain': finite-size correction C_l added to the simulated D on every level. 'yeh-hummer': C = xi k_B T / (6 pi eta L) with constant T = 298.15 K and eta = 0.89e-3 Pa s (zero for --orthoboxy); 'none': C = 0. Required, there is no default.",
    )
    p.add_argument(
        "--replicas",
        type=int,
        dest="n_replicas",
        default=None,
        action=action_not_less_than(1),
        nargs="+",
        help="R|Only for 'markov-chain': number of independent MD replicas per forward evaluation on each level, level 1 (finest) first. The replicas R_l of one evaluation (same parameters, different seeds) run concurrently and the chain uses their mean D. For runs of equal variance, the standard deviation of the mean is smaller than that of one run by sqrt(R_l); the likelihood is unchanged and applied to the mean. One value per level (len(--molecules) values), each >= 1. If omitted, one replica on every level.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        dest="overwrite",
        default=False,
        help="R|Only for 'build': replace an existing output file without asking (needed in non-interactive sessions). Result files of other algorithms are never overwritten.",
    )
    p.add_argument(
        "--seed",
        type=int,
        dest="seed",
        default=None,
        help="R|Seed of the random number generator of the Markov chain ('markov-chain') or of the random parameters and seeds of 'chemmodel-prep' (stored in the HDF5 file). If omitted, a random seed is drawn and printed.",
    )
    p.add_argument(
        "--models-dir",
        type=str,
        dest="models_dir",
        default="models",
        help="R|Directory holding the MD evaluations (<models-dir>/model_k/eval_j) of 'chemmodel-prep' and 'chemmodel-post'. Use a new directory for every phase, results of an earlier phase are never overwritten.",
    )
    p.add_argument(
        "--rmse-cost",
        type=str,
        dest="rmse_cost",
        choices=["calibration", "performance"],
        default=None,
        help="R|Costs w_i used for the RMSE and gamma of the MFMC estimator: 'calibration' (the costs the allocation was based on) or 'performance' (costs measured in the evaluation run). If omitted, the algorithm's default is used: 'performance' for 'mfmc' (reproduces paper I), 'calibration' for 'mfmc-run'.",
    )
    p.add_argument(
        "--forward-model",
        type=str,
        dest="forward_model",
        choices=FORWARD_MODELS,
        default=None,
        help="R|Forward model: 'dummy' (cheap stand-in for tests, not a result) or 'md' (LAMMPS + TRAVIS + msdiff). Required by 'markov-chain', 'mfmc-run', 'mfda-smoke', 'mfda-jobscript' and 'mfmc-jobscript', no default.",
    )
    p.add_argument(
        "--workdir",
        type=str,
        dest="workdir",
        default=None,
        help="R|Run directory holding the manifest, the evaluation cache (and MD output) and the results. If omitted: the current directory '.' for 'mfmc-run' and 'mfmc-jobscript', './mfda_run' for 'markov-chain' and its helpers.",
    )
    p.add_argument(
        "--chains",
        type=int,
        dest="n_chains",
        default=1,
        action=action_not_less_than(1),
        help="R|Number of independent chains, run concurrently as separate processes.",
    )
    p.add_argument(
        "--lammps-cmd",
        type=str,
        dest="lammps_cmd",
        default="mpirun -np {ncpu} lmp -i {input}",
        help="R|Command template to run LAMMPS (placeholders {ncpu} and {input}), only used with '--forward-model md'.",
    )
    p.add_argument(
        "--msdiff-cmd",
        type=str,
        dest="msdiff_cmd",
        default="msdiff",
        help="R|msdiff executable (name or path) used by the MD forward model of 'mfmc-run' (default: 'msdiff' from PATH). The command and its version are recorded in the manifest and in every result.json; the version changes D.",
    )
    p.add_argument(
        "--print-level",
        type=int,
        dest="print_level",
        choices=[0, 1],
        default=0,
        help="R|0 = silent, 1 = debug output of the MFDA chains",
    )
    p.add_argument(
        "--cluster",
        type=str,
        dest="cluster",
        default=None,
        help="R|Built-in cluster profile (e.g. 'marvin') for 'mfda-jobscript' and 'mfmc-jobscript'.",
    )
    p.add_argument(
        "--cluster-file",
        type=is_file,
        dest="cluster_file",
        metavar="CLUSTER_FILE",
        default=None,
        help="R|Cluster profile file (TOML) for 'mfda-jobscript' and 'mfmc-jobscript', alternative to --cluster.",
    )
    p.add_argument(
        "--jobscript",
        type=str,
        dest="jobscript",
        default=None,
        help="R|Output file of 'mfda-jobscript' and 'mfmc-jobscript' (default: run-mfda-<cluster>.sh or run-mfmc-<cluster>.sh). An existing file is never overwritten.",
    )
    p.add_argument(
        "--budgets",
        type=float,
        dest="budgets",
        nargs="+",
        default=None,
        help="R|Budgets of 'mfmc-run' in core-seconds (space separated); the performance phase is run for each.",
    )
    p.add_argument(
        "--protocol",
        type=str,
        dest="protocol",
        choices=["paper1", "paper1-exact", "mfda"],
        default="paper1",
        help="R|MD protocol of 'mfmc-run': 'paper1' (1 ns equilibration + 2 ns production, as paper I, resumable via restart files), 'paper1-exact' (bitwise replay of paper I: no restart command, no resume) or 'mfda' (shortened).",
    )
    p.add_argument(
        "--total-cpus",
        type=int,
        dest="total_cpus",
        default=None,
        action=action_not_less_than(1),
        help="R|Cores that 'mfmc-run' may use for concurrent MD evaluations (default: $SLURM_NTASKS, else the ranks of the largest system). Required by 'mfmc-jobscript'.",
    )
    p.add_argument(
        "--ncpu-override",
        type=str,
        dest="ncpu_override",
        nargs="+",
        default=None,
        metavar="N=RANKS",
        help="R|MPI ranks per number of molecules for 'mfmc-run', e.g. '1024=6 512=4' (TOML: ncpu_override = {1024 = 6, 512 = 4}). Others use calc_cpus. Not part of the cache key.",
    )
    p.add_argument(
        "--stop-after",
        type=str,
        dest="stop_after",
        choices=["calibration"],
        default=None,
        help="R|'mfmc-run': stop after the calibration and model selection and print the table (models, rho, sigma, w, selection, gamma, m* per budget).",
    )
    p.add_argument(
        "--calibration-from",
        type=is_file,
        dest="calibration_from",
        metavar="HDF5_FILE",
        default=None,
        help="R|'mfmc-run': skip the calibration and take sigma, rho and w from this paper-I-format calibration file.",
    )
    p.add_argument(
        "--replay-from",
        type=is_file,
        dest="replay_from",
        metavar="HDF5_FILE",
        default=None,
        help="R|'mfmc-run': use the stored parameters and seeds (/models/lj_params, charges, seeds) of this paper-I-format calibration file instead of drawing samples; the MD runs are done again. Without a charges dataset in the file, the OPC3 charge is used.",
    )
    p.add_argument(
        "--replay-performance-from",
        type=str,
        dest="replay_performance_from",
        nargs="+",
        default=None,
        metavar="BUDGET=OMS_FILE",
        help="R|'mfmc-run': per budget a paper-I-format performance file whose stored parameters and seeds are evaluated again, e.g. '1e5=/path/oms_1e5/x_oms.hdf5' (TOML: replay_performance_from = {\"1e5\" = \"/path\"}).",
    )
    p.add_argument(
        "--replay-use-oms-allocation",
        action="store_true",
        dest="replay_use_oms_allocation",
        default=False,
        help="R|'mfmc-run': use the models and n_evals of the replayed performance files instead of the computed allocation. Without this flag a difference is an error.",
    )
    p.add_argument(
        "--claim-timeout",
        type=float,
        dest="claim_timeout",
        default=1800.0,
        help="R|'mfmc-run': seconds without heartbeat after which the claim of another (probably dead) job on an evaluation may be taken over.",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"{name} {__version__}",
        help="R|Show version and exit.",
    )
    return p


def config_to_argv(p: argparse.ArgumentParser, options: dict[str, Any]) -> list[str]:
    """Translate the contents of a configuration file into command line tokens.

    Going through the parser (instead of updating the parsed namespace) keeps
    all type conversions, ``choices`` and value checks of the command line.

    Parameters
    ----------
    p : argparse.ArgumentParser
        Parser defining the valid options.
    options : dict[str, Any]
        Mapping from option name to value, as read from the TOML file. A key is
        either the destination name (e.g. ``n_molecules``) or the name of a
        long option (e.g. ``molecules``); ``-`` and ``_`` are interchangeable.

    A flag (``store_true`` option) set to ``false`` in the file emits no
    token. It therefore does not switch off the same flag given on the
    command line.

    Returns
    -------
    list[str]
        Command line tokens equivalent to the configuration file.

    Raises
    ------
    SystemExit
        If a key is unknown or a value has the wrong form (reported through
        ``p.error``, like an invalid command line).
    """
    # map every accepted spelling of a key to its action
    lookup: dict[str, argparse.Action] = {}
    # pylint: disable=protected-access
    for action in p._actions:
        if action.dest in ("help", "version", "config"):
            continue
        lookup[action.dest.replace("-", "_")] = action
        for opt in action.option_strings:
            lookup[opt.lstrip("-").replace("-", "_")] = action

    tokens: list[str] = []
    for key, value in options.items():
        match = lookup.get(key.replace("-", "_"))
        if match is None:
            p.error(f"unknown option '{key}' in configuration file")
        action = match

        # longest option string is the most descriptive one
        flag = max(action.option_strings, key=len)
        if action.nargs == 0:  # store_true flags take no value
            if not isinstance(value, bool):
                p.error(f"option '{key}' in configuration file must be true or false")
            if value:
                tokens.append(flag)
            continue
        if isinstance(value, dict) and action.nargs in ("+", "*"):
            # a TOML table becomes KEY=VALUE tokens (e.g. ncpu_override = {1024 = 6})
            value = [f"{k}={v}" for k, v in value.items()]
        values = value if isinstance(value, list) else [value]
        if isinstance(value, bool) or any(isinstance(v, (bool, dict)) for v in values):
            p.error(f"invalid value for option '{key}' in configuration file")
        tokens += [flag, *(str(v) for v in values)]

    return tokens


def parse_args(
    p: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Parse command line arguments, including an optional TOML configuration file.

    The configuration file is read after the first pass over the command line.
    Its options are appended to the command line and parsed again, so they
    override the options given on the command line (as in the AIMD setup tool).
    The file wins on purpose: it is the record of what was run, and
    ``markov-chain`` and ``mfmc-run`` store a copy of it in their ``--workdir``.
    The algorithm is the exception: ``-a`` and the ``algorithm`` key must agree,
    because a silent override could start a run instead of the command meant.
    A helper of `HELPER_ALGORITHMS` given with ``-a`` is accepted together with
    the TOML of its run and then runs.
    Afterwards `resolve_run_defaults` requires ``--forward-model`` where it is
    used and sets the default ``--workdir``.

    Parameters
    ----------
    p : argparse.ArgumentParser
        Parser created by `parser`.
    argv : Sequence[str], optional
        Command line arguments, by default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.

    Raises
    ------
    SystemExit
        If the command line or the configuration file is invalid, or ``-a`` and
        the ``algorithm`` key name different algorithms (and ``-a`` is not a
        helper of the one in the file), or ``--forward-model`` is missing where
        the algorithm needs it, or no algorithm is given.
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(args_list)
    if args.config is None:
        return resolve_run_defaults(p, args)

    try:
        with open(args.config, "rb") as f:
            options = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        p.error(f"cannot parse configuration file '{args.config}': {exc}")

    merged = p.parse_args(args_list + config_to_argv(p, options))
    # args.algorithm is None unless -a was given, because the default is None
    if args.algorithm is not None and merged.algorithm != args.algorithm:
        if HELPER_ALGORITHMS.get(args.algorithm) != merged.algorithm:
            p.error(
                f"'-a {args.algorithm}' contradicts algorithm = '{merged.algorithm}' "
                f"in '{args.config}'. Remove one of them or make them equal. "
                "Only a helper may be combined with the TOML of its run: "
                + ", ".join(f"{h} with {r}" for h, r in HELPER_ALGORITHMS.items())
                + "."
            )
        merged.algorithm = args.algorithm
    return resolve_run_defaults(p, merged)
