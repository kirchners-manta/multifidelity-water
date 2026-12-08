"""Build the configuration of the sampler from the command-line arguments.

Technical side. The functions here turn the values that argparse stores (or
that a manifest holds) into the :class:`~.engine.MFDAConfig` that the sampler
reads. They contain no part of the algorithm. :func:`build_config` starts from
the argument namespace, :func:`make_config` from plain values.

The rules a configuration must obey (number of levels, lengths, signs) are
checked in :class:`~.engine.MFDAConfig`. Only what depends on how an option is
written on the command line is handled here: a single value that stands for
all levels, a missing required option, a number of likelihood widths or
replicas that differs from the number of levels, and the name of a parameter
subset (``--params``). The name of the correction method
(``--fs-correction``) is resolved in :func:`.finite_size.resolve_fs_corrections`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from .engine import MFDAConfig
from .finite_size import resolve_fs_corrections
from .problem import FREE_MASKS, PRIOR_MEANS, PRIOR_WIDTHS


def as_int_list(value: int | Sequence[int] | None) -> list[int]:
    """Normalise a command line value to a list of ints.

    The ``action_not_less_than`` argparse action stores a single value as a
    scalar and several values as a list; an option that was not given is
    ``None``.

    Parameters
    ----------
    value : int, Sequence[int] or None
        Value as stored in the argument namespace.

    Returns
    -------
    list[int]
        The values as a list (empty for ``None``).
    """
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    return [int(v) for v in value]


def resolve_subchain_lengths(
    lengths: int | Sequence[int] | None, n_levels: int
) -> list[int]:
    """Expand a single ``--mcsubchainlength`` value to all coarse levels.

    Parameters
    ----------
    lengths : int, Sequence[int] or None
        Subchain lengths as given on the command line.
    n_levels : int
        Number of levels ``eta`` (``len(--molecules)``).

    Returns
    -------
    list[int]
        The lengths unchanged, or one value repeated ``n_levels - 1`` times if
        exactly one value was given. ``None`` is returned as an empty list so
        that :class:`MFDAConfig` reports the wrong length.
    """
    values = as_int_list(lengths)
    if len(values) == 1:
        return values * max(n_levels - 1, 0)
    return values


def as_float_list(value: float | Sequence[float] | None) -> list[float]:
    """Normalise a command line value to a list of floats.

    Parameters
    ----------
    value : float, Sequence[float] or None
        Value as stored in the argument namespace.

    Returns
    -------
    list[float]
        The values as a list (empty for ``None``).
    """
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(v) for v in value]


def resolve_likelihood_settings(
    args: argparse.Namespace,
) -> tuple[list[float], list[float]]:
    """Resolve ``--likelihood-widths`` and ``--fs-correction`` to per-level lists.

    Neither option has a default: both must be given explicitly.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments (``n_molecules``, ``likelihood_widths``,
        ``fs_correction``, ``orthoboxy``).

    Returns
    -------
    likelihood_widths : list[float]
        Likelihood width ``t_l`` per level.
    fs_corrections : list[float]
        Finite-size correction ``C_l`` per level in 1e-9 m^2/s.

    Raises
    ------
    ValueError
        If an option is missing, the number of likelihood widths differs from the
        number of levels, or the correction method is unknown.
    """
    molecules = as_int_list(args.n_molecules)
    if args.likelihood_widths is None:
        raise ValueError(
            "--likelihood-widths is required: one likelihood width t_k per level "
            "(len(--molecules) values, 0 is allowed)."
        )
    if args.fs_correction is None:
        raise ValueError("--fs-correction is required: 'yeh-hummer' or 'none'.")
    widths = as_float_list(args.likelihood_widths)
    if len(widths) != len(molecules):
        raise ValueError(
            f"--likelihood-widths needs one value per level: {len(molecules)} "
            f"(len(--molecules)), got {len(widths)}."
        )
    corr = resolve_fs_corrections(
        args.fs_correction, molecules, bool(getattr(args, "orthoboxy", False))
    )
    return widths, corr


def resolve_replicas(args: argparse.Namespace) -> list[int]:
    """Resolve ``--replicas`` to the number of replicas per level.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments (``n_molecules``, ``n_replicas``).

    Returns
    -------
    list[int]
        Number of replicas per level (level 1 first); one replica on every
        level if the option was omitted.

    Raises
    ------
    ValueError
        If the number of values differs from the number of levels. A single
        value is not repeated for all levels, because the levels differ
        strongly in cost.
    """
    n_levels = len(as_int_list(args.n_molecules))
    if args.n_replicas is None:
        return [1] * n_levels
    values = as_int_list(args.n_replicas)
    if len(values) != n_levels:
        raise ValueError(
            f"--replicas needs one value per level: {n_levels} "
            f"(len(--molecules)), got {len(values)}."
        )
    return values


def build_config(args: argparse.Namespace) -> MFDAConfig:
    """Build the algorithm settings from the command line arguments.

    Only CLI-specific work is done here (normalising list values, resolving
    the finite-size corrections); all algorithm rules are checked by
    :class:`MFDAConfig`. The number of levels is ``len(--molecules)``;
    ``--models`` is ignored.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.

    Returns
    -------
    MFDAConfig
        Algorithm settings.

    Raises
    ------
    ValueError
        If ``--molecules``, ``--likelihood-widths`` or ``--fs-correction`` is
        missing, the number of likelihood widths or replicas differs from the
        number of levels, the correction method or the value of ``--params``
        is unknown, or :class:`MFDAConfig` rejects the settings.
    """
    molecules = as_int_list(args.n_molecules)
    if not molecules:
        raise ValueError("--molecules is required.")
    sub = resolve_subchain_lengths(args.n_mc_subchain_lengths, len(molecules))
    widths, corr = resolve_likelihood_settings(args)
    return make_config(
        molecules,
        sub,
        args.params,
        int(args.n_mc_chain_length),
        int(args.n_mc_burnin),
        likelihood_widths=widths,
        fs_corrections=corr,
        replicas=resolve_replicas(args),
        print_level=args.print_level,
    )


def make_config(
    molecules: Sequence[int],
    subchain_lengths: Sequence[int],
    params: str,
    chain_length: int,
    n_burnin: int,
    *,
    likelihood_widths: Sequence[float],
    fs_corrections: Sequence[float],
    replicas: Sequence[int] = (),
    print_level: int = 0,
) -> MFDAConfig:
    """Build the :class:`MFDAConfig` with the OPC3 prior ``N(mu, diag(s**2))``.

    The prior mean ``mu``, the widths ``s`` (shared by the prior and the
    proposal kernel) and the calibrated components of each ``params`` choice
    are the constants of :mod:`.problem`.

    Parameters
    ----------
    molecules : Sequence[int]
        Molecule numbers per level (level 1 = finest).
    subchain_lengths : Sequence[int]
        Subchain lengths for levels ``2..eta``.
    params : str
        Which parameters are calibrated: ``"lj"``, ``"q"`` or ``"lj-q"``.
    chain_length : int
        Fine-level steps ``M_1`` kept after the burn-in.
    n_burnin : int
        Burn-in steps ``B`` on the fine level (run in addition to ``M_1``).
    likelihood_widths : Sequence[float]
        Likelihood width ``t_l`` per level (level 1 first), 1e-9 m^2/s.
    fs_corrections : Sequence[float]
        Finite-size correction ``C_l`` per level (level 1 first), 1e-9 m^2/s.
    replicas : Sequence[int]
        Number of replicas ``R_l`` per level (level 1 first); empty for one
        replica on every level.
    print_level : int
        ``0`` = silent, ``1`` = debug.

    Returns
    -------
    MFDAConfig
        Algorithm settings.

    Raises
    ------
    ValueError
        If ``params`` is unknown or :class:`MFDAConfig` rejects the settings.
    """
    if params not in FREE_MASKS:
        raise ValueError(f"Unknown params '{params}', choose from {list(FREE_MASKS)}.")

    # the same widths serve as prior width and as kernel width (s_c of the SI)
    return MFDAConfig(
        molecules=tuple(int(n) for n in molecules),
        subchain_lengths=tuple(int(m) for m in subchain_lengths),
        means=PRIOR_MEANS,
        kernel_noise=PRIOR_WIDTHS,
        free_mask=np.array(FREE_MASKS[params], dtype=bool),
        chain_length=int(chain_length),
        n_burnin=int(n_burnin),
        likelihood_widths=tuple(float(v) for v in likelihood_widths),
        fs_corrections=tuple(float(v) for v in fs_corrections),
        replicas=tuple(int(m) for m in replicas),
        print_level=print_level,
    )
