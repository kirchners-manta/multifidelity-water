"""Multifidelity delayed-acceptance MCMC (MFDA): the sampling algorithm.

Engine. This module is the mathematical core of ``markov-chain``: the sampler
that is to be compared with the pseudocode of the SI (section "Algorithms of
the Multifidelity Delayed Acceptance MCMC Method"). It reads and writes no
files and starts no programs. The algorithm follows the multilevel delayed
acceptance scheme (MLDA) of Lykkegaard et al., arXiv:2202.03876.

Where the algorithms of the SI are implemented:

=====================  ====================================================
SI algorithm           Code
=====================  ====================================================
``MarkovChain``        :func:`run_chain`; its last step, the estimator, is
                       :func:`mfda_estimator`
``MultifidelityMCMC``  :func:`multifidelity_markov_chain` (the loop) and
                       :func:`mfda_step` (one pass through the loop body)
``ChemicalMH``         :func:`chemical_mh`
``AcceptanceProb``     :func:`acceptance_probability`
``ForwardModelEval``   the argument ``forward``, a callable with the interface
                       :class:`mfwater.md.forward_model.ForwardModel`
=====================  ====================================================

The problem data of the SI are the proposal kernel ``Q``
(:func:`proposal_kernel`), the prior ``pi_prior`` (:func:`log_prior`) and the
likelihoods ``L_l`` (:func:`log_likelihood`). All settings are passed in one
object, :class:`MFDAConfig`. The samples ``X`` and the proposals ``X'`` of all
levels are collected in :class:`ChainState`.

What in this module is not mathematics
--------------------------------------
* The error messages of :class:`MFDAConfig` name command-line options
  (``--molecules``, ``--mcchainlength`` and others), because the class also
  checks the values given by the user.
* :func:`multifidelity_markov_chain` and :func:`chemical_mh` print one line at
  the start and at the end of every chain if ``print_level`` is 1.
* The field ``replicas`` of :class:`MFDAConfig` is validated here but enters no
  formula; the average over the replicas is formed by the forward model.
* :func:`run_chain` takes the seed of the run, does not use it and only copies
  it into :class:`ChainResult`.

Mathematics that is not in this module
--------------------------------------
The estimator of a run with several chains is the mean of the estimators of
the chains, and it is reported with the standard deviation between the chains
(``ddof=1``). Both are computed where the summary file is written
(``result_files.write_summary``) and once more for the printed output
(``run_manager.markov_chain_eval``). They are not part of the SI pseudocode.
The finite-size corrections ``C_l`` are computed in ``finite_size.py`` and
enter this module as numbers.

Notation
--------
The docstrings use the symbols of the SI. Levels are numbered ``1..eta`` with
level 1 the finest (largest number of molecules ``N_1``) and level ``eta`` the
coarsest. The level is called ``i`` in the sampler, ``l`` in the likelihood
and the other problem data, and ``m < n`` in ``AcceptanceProb``; ``j`` counts
the steps of a chain, and ``k`` is the position of the proposal in a subchain.
The symbols correspond to the following names in the code:

=========================  ===================================================
SI symbol                  Code
=========================  ===================================================
``eta``, ``N_l``           ``config.n_levels``, ``config.molecules``
``M_1``, ``B``             ``config.chain_length``, ``config.n_burnin``
``M~_l`` (``l >= 2``)      ``config.subchain_lengths``, entry ``l - 2``
``M``                      argument ``length``
``mu``, ``s_c``            ``config.means``, ``config.kernel_noise``
calibrated components      ``config.free_mask``
``t_l``, ``C_l``           ``config.likelihood_widths``, ``config.fs_corrections``
``R_l``                    ``config.replicas`` (used by the forward model only)
``D^exp_h``                ``REFERENCE_DIFFUSION_COEFFICIENTS``
``i``                      argument ``level``
``m``, ``n``               ``level``, ``level + 1``
``theta^i_j``, ``theta'``  ``current``, ``proposal``
``k``, ``u``, ``p``        ``k``, ``u``, ``p``
``D_N(vartheta)``          ``forward(N, vartheta)``
``X``, ``X'``              ``state.samples``, ``state.proposals``
``theta_hat``              ``ChainResult.estimator``
=========================  ===================================================

All lists over the levels start at index 0, so level ``l`` is entry ``l - 1``.
The step counter ``j`` has no name in the code, except in :func:`run_chain`,
where ``step`` is ``j + 1``. In :func:`mfda_estimator` and
:meth:`ChainState.truncate_front` the loop variable ``i`` is the list index,
that is, the level minus one. The noise ``s_l`` of the SI does not occur in
the code; the widths ``t_l`` are passed as numbers.

Every step on a level ``i < eta`` runs a subchain of the fixed length
``M~_{i+1}`` on level ``i + 1``, picks one of its states uniformly as proposal
and accepts or rejects it with the delayed-acceptance probability. The
coarsest level uses a Metropolis-Hastings step with a Gaussian random-walk
proposal.

Only the calibrated components of the parameter vector
``theta = (eps, sigma, q)`` are changed by the sampler. The others stay exactly
at their prior mean (reduced parameter space).

Forward model
-------------
The sampler calls ``forward(N, vartheta)`` whenever it needs the diffusion
coefficient ``D_N(vartheta)`` of a sample or a proposal ``vartheta``, also for
a pair ``(N, vartheta)`` it has asked for before. It relies on the callable
returning the same value for the same arguments, which is the rule of the SI
that ``D_N(vartheta)`` "is computed only once per chain and reused whenever it
is needed again". Storing the values is the task of the callable and not of
this module.

Random numbers
--------------
All random numbers of the sampler come from the one generator ``rng`` that is
passed through all functions. The forward model must not use it. The draws are
made in a fixed order: the initial sample; in every step of
:func:`chemical_mh` the proposal and then ``u``; in every step of
:func:`mfda_step`, after the subchain is complete, the index ``k`` and then
``u``. This is the order given in the SI.

Differences from the pseudocode
-------------------------------
The code deviates from the pseudocode in two places. Neither of them changes
the distribution of the samples.

1. :func:`run_chain` performs the ``B + M_1`` steps on level 1 by calling
   :func:`mfda_step` in its own loop instead of calling ``MultifidelityMCMC``
   for level 1, because it has to record the lengths of ``X`` and ``X'`` after
   step ``B`` in order to discard the burn-in. The SI names this loop in the
   paragraph on the implementation.
2. Likelihood, prior and acceptance ratios are computed as logarithms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..md.forward_model import ForwardModel
from .problem import REFERENCE_DIFFUSION_COEFFICIENTS


# eq=False: array fields make the generated __eq__/__hash__ unusable (ambiguous
# truth value of array comparison, unhashable arrays); identity semantics are used.
@dataclass(frozen=True, eq=False)
class MFDAConfig:
    """Immutable settings of the MFDA algorithm (the problem data of the SI).

    The fields ``molecules`` to ``fs_corrections`` define the sampler. The two
    last fields, ``print_level`` and ``replicas``, enter no formula: the first
    switches progress output on, the second is only validated and carried
    along for the code that builds the forward model.

    The experimental reference values of the likelihood are not a field. They
    are the constant
    :data:`mfwater.algo_mfda.problem.REFERENCE_DIFFUSION_COEFFICIENTS`.

    The error messages name the command-line options, because the class is also
    the place where the values given by the user are checked.

    Parameters
    ----------
    molecules : tuple[int, ...]
        Number of molecules ``N_1 > N_2 > ... > N_eta`` per level (level 1 = finest).
    subchain_lengths : tuple[int, ...]
        Fixed subchain lengths ``M~_2 ... M~_eta``; entry ``l - 2`` is ``M~_l``.
    means : np.ndarray
        Prior means ``mu`` (also the value of all non-calibrated components), shape ``(3,)``.
    kernel_noise : np.ndarray
        Standard deviations ``s_c``, that is ``(s_eps, s_sigma, s_q)``, shape
        ``(3,)``. Prior and proposal kernel share them, as in the SI.
    free_mask : np.ndarray
        Boolean array of shape ``(3,)``, ``True`` for the calibrated components
        (the set that the SI writes as a calligraphic C).
    chain_length : int
        Number of fine-level steps ``M_1`` that are kept after the burn-in.
    n_burnin : int
        Number of burn-in steps ``B`` on the fine level; the chain runs
        ``B + M_1`` fine steps in total and the first ``B`` are discarded.
    likelihood_widths : tuple[float, ...]
        Likelihood width ``t_l`` per level (level 1 first), in
        1e-9 m^2/s. No default: ``0`` is a legal value, the choice is the caller's.
        The posterior sampled on level 1 is the one with ``t_1``.
    fs_corrections : tuple[float, ...]
        Finite-size correction ``C_l`` added to ``D`` per level (level 1 first),
        in 1e-9 m^2/s.
    print_level : int
        ``0`` = silent, ``1`` = one line at the start and at the end of every
        subchain.
    replicas : tuple[int, ...]
        Number of replicas ``R_l`` per level (level 1 first), that is, of
        independent simulations whose mean ``D`` enters the likelihood. Default
        (empty): one replica on every level. The algorithm does not use it; the
        forward model passed to the chain does the averaging.

    Raises
    ------
    ValueError
        If array shapes are inconsistent, no component is free, molecule
        numbers are not strictly descending, a length is out of range, or the
        number of subchain lengths, likelihood widths, corrections or replicas
        does not match the number of levels, or a likelihood width is negative
        or not finite, or a correction is not finite, or a number of replicas
        is below one.
    """

    molecules: tuple[int, ...]
    subchain_lengths: tuple[int, ...]
    means: np.ndarray
    kernel_noise: np.ndarray
    free_mask: np.ndarray
    chain_length: int
    n_burnin: int
    likelihood_widths: tuple[float, ...]
    fs_corrections: tuple[float, ...]
    print_level: int = 0
    replicas: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate the configuration and make the arrays read-only.

        An empty ``replicas`` is replaced by one replica on every level.

        Raises
        ------
        ValueError
            If a setting is invalid; the cases are listed in the class
            docstring.
        """
        if not self.replicas:
            object.__setattr__(self, "replicas", (1,) * len(self.molecules))
        if len(self.molecules) < 2:
            raise ValueError(
                "At least two levels are required (--molecules needs two or more values)."
            )
        if any(a <= b for a, b in zip(self.molecules[:-1], self.molecules[1:])):
            raise ValueError(
                "Molecule numbers must be strictly descending (level 1 = finest), "
                f"got {list(self.molecules)}."
            )
        if len(self.subchain_lengths) != len(self.molecules) - 1:
            raise ValueError(
                f"Expected {len(self.molecules) - 1} subchain lengths "
                f"(--mcsubchainlength, levels 2..{len(self.molecules)}), "
                f"got {len(self.subchain_lengths)}."
            )
        if any(m < 1 for m in self.subchain_lengths):
            raise ValueError(
                f"Subchain lengths must be >= 1, got {list(self.subchain_lengths)}."
            )
        if self.chain_length < 1:
            raise ValueError(f"--mcchainlength must be >= 1, got {self.chain_length}.")
        if self.n_burnin < 0:
            raise ValueError(f"--mcburnin must be >= 0, got {self.n_burnin}.")
        for name, option in (
            ("likelihood_widths", "--likelihood-widths"),
            ("fs_corrections", "--fs-correction"),
            ("replicas", "--replicas"),
        ):
            values = getattr(self, name)
            if len(values) != len(self.molecules):
                raise ValueError(
                    f"Expected {len(self.molecules)} values for {name} ({option}, "
                    f"one per level, same length as --molecules), got {len(values)}."
                )
            if not all(np.isfinite(v) for v in values):
                raise ValueError(f"{name} must be finite, got {list(values)}.")
        if any(v < 0 for v in self.likelihood_widths):
            raise ValueError(
                f"likelihood widths (--likelihood-widths) must be >= 0, got {list(self.likelihood_widths)}."
            )
        if any(m < 1 for m in self.replicas):
            raise ValueError(
                f"replicas (--replicas) must be >= 1, got {list(self.replicas)}."
            )
        if not (self.means.shape == self.kernel_noise.shape == self.free_mask.shape):
            raise ValueError("means, kernel_noise and free_mask must share one shape.")
        if not np.any(self.free_mask):
            raise ValueError(
                "No free parameter: at least one component must be calibrated."
            )
        # Frozen only blocks attribute assignment; read-only copies of the arrays
        # also protect their contents (and the caller's arrays stay untouched).
        for name in ("means", "kernel_noise", "free_mask"):
            arr = np.array(getattr(self, name))
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def level_settings(self, level: int) -> tuple[float, float]:
        """Return the likelihood settings ``(t_l, C_l)`` of a level ``l``.

        Parameters
        ----------
        level : int
            Level (1-based).

        Returns
        -------
        tuple[float, float]
            Likelihood width and finite-size correction of that level.
        """
        return self.likelihood_widths[level - 1], self.fs_corrections[level - 1]

    @property
    def n_levels(self) -> int:
        """Number of levels ``eta``.

        Returns
        -------
        int
            ``len(molecules)``.
        """
        return len(self.molecules)

    def subchain_length(self, level: int) -> int:
        """Return the fixed subchain length ``M~_l`` of a level ``l >= 2``.

        Parameters
        ----------
        level : int
            Level (1-based) on which the subchain runs.

        Returns
        -------
        int
            Subchain length on that level.
        """
        return self.subchain_lengths[level - 2]


@dataclass
class ChainState:
    """Storage of the samples ``X`` and the proposals ``X'`` of all levels.

    These are the arrays ``X`` and ``X'`` of the SI (``MarkovChain``), which
    :func:`mfda_step` and :func:`chemical_mh` extend in place. Row ``i`` of the
    SI is the list with index ``i - 1``. The proposal list of the coarsest
    level stays empty, because ``X'`` has no row ``eta``. The initial sample
    of a chain or subchain is not stored.

    Parameters
    ----------
    samples : list[list[np.ndarray]]
        Chain samples per level.
    proposals : list[list[np.ndarray]]
        Proposals per level (one per sample for the levels ``i < eta``).
    """

    samples: list[list[np.ndarray]]
    proposals: list[list[np.ndarray]]

    @classmethod
    def empty(cls, n_levels: int) -> ChainState:
        """Create an empty state.

        Parameters
        ----------
        n_levels : int
            Number of levels.

        Returns
        -------
        ChainState
            State with empty lists for every level.
        """
        return cls([[] for _ in range(n_levels)], [[] for _ in range(n_levels)])

    def lengths(self) -> tuple[list[int], list[int]]:
        """Return the current list lengths.

        Returns
        -------
        tuple[list[int], list[int]]
            Lengths of the sample lists and of the proposal lists, per level.
        """
        return (
            [len(s) for s in self.samples],
            [len(p) for p in self.proposals],
        )

    def truncate_front(self, n_samples: list[int], n_proposals: list[int]) -> None:
        """Discard the first entries of every list in place (burn-in).

        Parameters
        ----------
        n_samples : list[int]
            Number of leading samples to drop per level.
        n_proposals : list[int]
            Number of leading proposals to drop per level.
        """
        for i in range(len(self.samples)):
            del self.samples[i][: n_samples[i]]
            del self.proposals[i][: n_proposals[i]]


@dataclass
class ChainResult:
    """Result of one MFDA chain: ``X``, ``X'`` and the estimator after the burn-in.

    The row of level 1 is a Markov chain that targets the posterior of level 1.
    The row of a level ``i >= 2`` consists of subchains, each of which restarts
    from the current sample of level ``i - 1``; in general it is therefore not
    a sample of the posterior of level ``i``. For the same reason the single
    entries of ``contributions`` are not corrections between the posteriors of
    two levels. Only their sum, the estimator, has a meaning.

    Parameters
    ----------
    samples : list[np.ndarray]
        Row ``i`` of ``X`` at index ``i - 1``, shape ``(K_i, 3)``.
    proposals : list[np.ndarray]
        Row ``i`` of ``X'`` at index ``i - 1``, shape ``(K_i, 3)``; empty for the
        coarsest level.
    estimator : np.ndarray
        Multilevel estimator ``theta_hat = (eps, sigma, q)`` of the posterior
        mean, see :func:`mfda_estimator`.
    contributions : list[np.ndarray]
        Contribution of each level to the estimator (level 1 first).
    seed : int or None
        Seed entropy of the run (``None`` if not recorded). It is not used by
        the sampler; the caller stores it with the result.
    n_burnin : int
        Number of discarded burn-in steps ``B`` on the fine level (the chain ran
        ``B + M_1`` fine steps, the stored lists hold the ``M_1`` kept ones).
    """

    samples: list[np.ndarray]
    proposals: list[np.ndarray]
    estimator: np.ndarray
    contributions: list[np.ndarray]
    seed: int | None
    n_burnin: int


def run_chain(
    config: MFDAConfig,
    forward: ForwardModel,
    rng: np.random.Generator,
    seed: int | None = None,
) -> ChainResult:
    """Run one MFDA chain on the finest level (SI: ``MarkovChain``).

    The three steps of ``MarkovChain`` are: draw the initial sample
    ``theta^1_0 ~ Q(mu, .)``, generate the chain on level 1, and compute the
    estimator ``theta_hat`` (:func:`mfda_estimator`).

    The chain runs ``B + M_1`` fine-level steps (``B = config.n_burnin``,
    ``M_1 = config.chain_length``). All entries (all levels, samples and
    proposals) produced during the first ``B`` fine-level steps, including
    their subchains, are discarded, so the finest level keeps ``K_1 = M_1``
    samples and level ``i + 1`` keeps ``K_{i+1} = K_i * M~_{i+1}`` samples.

    The loop over the fine-level steps is the loop of ``MultifidelityMCMC``
    for level 1. It is written out here because the lengths of all lists have
    to be recorded after step ``B``.

    Parameters
    ----------
    config : MFDAConfig
        Algorithm settings, including chain length and burn-in.
    forward : ForwardModel
        Forward model ``forward(n_molecules, theta) -> D``. It must return the
        same value whenever it is called again with the same arguments.
    rng : np.random.Generator
        The single random number generator of the algorithm.
    seed : int, optional
        Seed entropy, only stored in the result.

    Returns
    -------
    ChainResult
        Post-burn-in samples, proposals and estimator.
    """
    state = ChainState.empty(config.n_levels)

    # initial sample theta^1_0 ~ Q(mu, .) on the calibrated components; because
    # kernel and prior share the widths s_c, this is a draw from the prior
    current = proposal_kernel(config.means, config.kernel_noise, rng, config.free_mask)

    # B = 0 keeps everything, i.e. cut at zero entries
    cut: tuple[list[int], list[int]] = ([0] * config.n_levels, [0] * config.n_levels)
    for step in range(1, config.n_burnin + config.chain_length + 1):
        current = mfda_step(current, 1, config, state, forward, rng)
        if step == config.n_burnin:
            # list lengths after step B mark the end of the burn-in on every level
            cut = state.lengths()

    state.truncate_front(*cut)

    # reshape: an empty list (proposals of the coarsest level) becomes shape (0, 3)
    samples = [np.asarray(s, dtype=float).reshape(-1, 3) for s in state.samples]
    proposals = [np.asarray(p, dtype=float).reshape(-1, 3) for p in state.proposals]
    estimator, contributions = mfda_estimator(samples, proposals)

    return ChainResult(
        samples, proposals, estimator, contributions, seed, config.n_burnin
    )


def mfda_step(
    current: np.ndarray,
    level: int,
    config: MFDAConfig,
    state: ChainState,
    forward: ForwardModel,
    rng: np.random.Generator,
) -> np.ndarray:
    """Perform one delayed-acceptance step on a level ``i < eta``.

    This is one pass through the loop of ``MultifidelityMCMC`` (SI), the step
    from ``theta^i_j`` to ``theta^i_{j+1}``. It runs a subchain of the fixed
    length ``M~_{i+1}`` on level ``i + 1``, starting from the current sample
    ``theta^i_j``: by recursion (:func:`multifidelity_markov_chain`) if
    ``i < eta - 1``, otherwise by :func:`chemical_mh`. Then it draws the
    subchain index ``k`` uniformly from ``{1, ..., M~_{i+1}}``, takes the
    subchain state ``theta^{i+1}_k`` as the proposal ``theta'^i_{j+1}`` and
    draws ``u``. If the proposal equals the current sample, the current sample
    is kept. Otherwise the proposal is accepted if ``u <= p``, with
    ``p = AcceptanceProb(i, i + 1, theta^i_j, theta'^i_{j+1})``
    (:func:`acceptance_probability`).

    The subchain always runs to its full length, also beyond ``k``, and all of
    its states are stored in ``state``. The SI states this as a requirement
    for an unbiased multilevel estimator.

    Parameters
    ----------
    current : np.ndarray
        Current sample ``theta^i_j``.
    level : int
        Level ``i`` of the step (1-based), ``1 <= i < eta``.
    config : MFDAConfig
        Algorithm settings.
    state : ChainState
        Storage that is appended to: one proposal and one sample on this
        level, and the samples and proposals of all coarser levels.
    forward : ForwardModel
        Forward model ``forward(n_molecules, theta) -> D``.
    rng : np.random.Generator
        The single random number generator of the algorithm.

    Returns
    -------
    np.ndarray
        Next sample ``theta^i_{j+1}`` (the accepted proposal or ``current``).
    """
    n_sub = config.subchain_length(level + 1)

    # the coarse subchain starts from the current sample
    if level + 1 == config.n_levels:
        subchain = chemical_mh(current, level + 1, n_sub, config, state, forward, rng)
    else:
        subchain = multifidelity_markov_chain(
            current, level + 1, n_sub, config, state, forward, rng
        )

    # the subchain index k is drawn after the full subchain is generated; the
    # number of draws is fixed
    k = int(rng.integers(1, n_sub + 1))
    proposal = subchain[k - 1]
    state.proposals[level - 1].append(proposal.copy())

    # u is drawn in every step, so the RNG stream does not depend on the branch taken
    u = rng.random()

    # The proposal equals the current sample if the subchain rejected all of
    # its steps up to step k (SI: "the subchain has not moved up to step k").
    # The next sample is then the current one whatever p is, so p is not
    # computed.
    if not np.array_equal(proposal, current):
        p = acceptance_probability(level, config, current, proposal, forward)
        if u <= p:
            current = proposal

    state.samples[level - 1].append(current.copy())
    return current


def multifidelity_markov_chain(
    initial_sample: np.ndarray,
    level: int,
    length: int,
    config: MFDAConfig,
    state: ChainState,
    forward: ForwardModel,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate a chain of ``M`` steps on a level ``i < eta``.

    This is the loop of ``MultifidelityMCMC`` (SI) over ``j = 0, ..., M - 1``;
    one pass through the loop is :func:`mfda_step`. The function is called for
    the subchains on the levels ``2..eta - 1``, with ``M = M~_i``. The chain on
    level 1, with ``M = B + M_1``, is generated by :func:`run_chain`.

    Parameters
    ----------
    initial_sample : np.ndarray
        Initial sample ``theta^i_0``.
    level : int
        Level ``i`` (1-based), ``1 <= i < eta``.
    length : int
        Number of steps ``M`` on this level.
    config : MFDAConfig
        Algorithm settings.
    state : ChainState
        Storage that is appended to (samples of this and all coarser levels).
    forward : ForwardModel
        Forward model ``forward(n_molecules, theta) -> D``.
    rng : np.random.Generator
        The single random number generator of the algorithm.

    Returns
    -------
    list[np.ndarray]
        The chain ``theta^i_1, ..., theta^i_M`` generated on this level.
    """
    current = initial_sample
    subchain: list[np.ndarray] = []

    if config.print_level == 1:
        print(f"MFDA:       level {level}, chain length {length}  start.")

    for _ in range(length):
        current = mfda_step(current, level, config, state, forward, rng)
        subchain.append(current)

    if config.print_level == 1:
        print(f"MFDA:       level {level}, chain length {length}  end.")

    return subchain


def chemical_mh(
    initial_sample: np.ndarray,
    level: int,
    length: int,
    config: MFDAConfig,
    state: ChainState,
    forward: ForwardModel,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Metropolis-Hastings on the coarsest level (SI: ``ChemicalMH``).

    Every step ``j`` draws a proposal ``theta' ~ Q(theta^i_j, .)`` and accepts
    it if ``u <= p``, with

    ``p = min(1, L_i(theta') pi_prior(theta') / (L_i(theta^i_j) pi_prior(theta^i_j)))``.

    Here ``i = eta`` is the coarsest level and ``L_i(vartheta)`` stands for
    ``L_i(D_{N_i}(vartheta))``. The kernel ``Q`` is symmetric and therefore does
    not appear in the ratio.

    Parameters
    ----------
    initial_sample : np.ndarray
        Initial sample ``theta^i_0``.
    level : int
        Level ``i``; here always the coarsest level, ``i = eta``.
    length : int
        Number of steps ``M``; here ``M = M~_eta``.
    config : MFDAConfig
        Algorithm settings.
    state : ChainState
        Storage that is appended to.
    forward : ForwardModel
        Forward model ``forward(n_molecules, theta) -> D``.
    rng : np.random.Generator
        The single random number generator of the algorithm.

    Returns
    -------
    list[np.ndarray]
        The chain ``theta^i_1, ..., theta^i_M``.
    """
    mols = config.molecules[level - 1]
    likelihood_width, fs_corr = config.level_settings(level)
    current = initial_sample
    subchain: list[np.ndarray] = []

    if config.print_level == 1:
        print(f"ChemicalMH: level {level}, chain length {length}  start.")

    for _ in range(length):
        proposal = proposal_kernel(current, config.kernel_noise, rng, config.free_mask)

        # D of the current sample is requested again in every step; the forward
        # callable returns the value it computed before (SI: it "must not be
        # computed anew with other seeds")
        d_prop = forward(mols, proposal)
        d_curr = forward(mols, current)

        # logarithms for numerical stability; the Gaussian kernel is symmetric and cancels
        log_r = (
            log_likelihood(d_prop, likelihood_width, fs_corr)
            + log_prior(proposal, config.means, config.kernel_noise, config.free_mask)
            - log_likelihood(d_curr, likelihood_width, fs_corr)
            - log_prior(current, config.means, config.kernel_noise, config.free_mask)
        )
        p = 1.0 if log_r >= 0 else float(np.exp(log_r))

        # u is drawn in every step so the RNG stream is independent of p
        u = rng.random()
        if u <= p:
            current = proposal

        state.samples[level - 1].append(current.copy())
        subchain.append(current)

    if config.print_level == 1:
        print(f"ChemicalMH: level {level}, chain length {length}  end.")

    return subchain


def acceptance_probability(
    level: int,
    config: MFDAConfig,
    current_sample: np.ndarray,
    proposal: np.ndarray,
    forward: ForwardModel,
) -> float:
    """Delayed-acceptance probability of a proposal from the coarser level.

    This is ``AcceptanceProb`` of the SI for the finer level ``m`` and the
    coarser level ``n``:

    ``p = min(1, L_m(theta') L_n(theta) / (L_m(theta) L_n(theta')))``.

    The function takes only ``m`` (the argument ``level``) and sets
    ``n = m + 1``, which is the only case that ``MultifidelityMCMC`` uses.
    ``L_l(vartheta)`` stands for ``L_l(D_{N_l}(vartheta))``: each of the two
    likelihoods, ``l = m`` and ``l = n``, is evaluated for the diffusion
    coefficient ``D_{N_l}`` of its own level, with the width ``t_l`` and the
    finite-size correction ``C_l`` of that level. The prior is the same on both
    levels, so it cancels and is not included.

    Parameters
    ----------
    level : int
        The finer level ``m`` (1-based, ``m < eta``); the coarser level is
        ``n = m + 1``.
    config : MFDAConfig
        Algorithm settings (``N_l``, ``t_l`` and ``C_l`` per level).
    current_sample : np.ndarray
        Current sample ``theta``.
    proposal : np.ndarray
        Proposed sample ``theta'``.
    forward : ForwardModel
        Forward model ``forward(n_molecules, theta) -> D``.

    Returns
    -------
    float
        Acceptance probability in ``[0, 1]``.
    """
    n_fine, n_coarse = config.molecules[level - 1], config.molecules[level]
    t_fine, c_fine = config.level_settings(level)
    t_coarse, c_coarse = config.level_settings(level + 1)

    # four forward evaluations; a repeated one returns the value computed before
    log_fine_prop = log_likelihood(forward(n_fine, proposal), t_fine, c_fine)
    log_fine_curr = log_likelihood(forward(n_fine, current_sample), t_fine, c_fine)
    log_coarse_prop = log_likelihood(forward(n_coarse, proposal), t_coarse, c_coarse)
    log_coarse_curr = log_likelihood(
        forward(n_coarse, current_sample), t_coarse, c_coarse
    )

    log_r = log_fine_prop + log_coarse_curr - log_fine_curr - log_coarse_prop
    return 1.0 if log_r >= 0 else float(np.exp(log_r))


def proposal_kernel(
    kernel_means: np.ndarray,
    kernel_noise: np.ndarray,
    rng: np.random.Generator,
    free_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Draw from the Gaussian kernel ``N(kernel_means, diag(kernel_noise**2))``.

    This is the proposal kernel ``Q(theta, .)`` of the SI, restricted to the
    calibrated components. It is used for the random-walk proposals of
    :func:`chemical_mh` and, centred at the prior mean, for the initial sample
    in :func:`run_chain`.

    Parameters
    ----------
    kernel_means : np.ndarray
        Centre of the Gaussian (current sample, or ``mu`` for the initial sample).
    kernel_noise : np.ndarray
        Standard deviations ``s_c``, same shape as ``kernel_means``.
    rng : np.random.Generator
        The single random number generator of the algorithm.
    free_mask : np.ndarray, optional
        Boolean mask of components to perturb; the others are copied unchanged.
        By default all components are perturbed.

    Returns
    -------
    np.ndarray
        The new sample.

    Raises
    ------
    ValueError
        If the input arrays do not have the same shape.
    """
    kernel_means = np.asarray(kernel_means, dtype=float)
    kernel_noise = np.asarray(kernel_noise, dtype=float)
    mask = (
        np.ones(kernel_means.shape, dtype=bool)
        if free_mask is None
        else np.asarray(free_mask, dtype=bool)
    )
    if not (kernel_means.shape == kernel_noise.shape == mask.shape):
        raise ValueError(
            "kernel_means, kernel_noise and free_mask must have the same shape."
        )

    # draw only for free components: fixed components stay exactly at their value
    proposal = kernel_means.copy()
    proposal[mask] = rng.normal(loc=kernel_means[mask], scale=kernel_noise[mask])
    return proposal


def log_likelihood(
    input_val: float, likelihood_width: float, fs_correction: float
) -> float:
    """Logarithmic likelihood of a diffusion coefficient given the reference data.

    This is the logarithm of the likelihood ``L_l`` of the SI for a level ``l``:

    ``log L_l(D) = -(Dbar_exp - D - C_l)^2 / (2 (sigma_exp^2 + t_l^2))``

    ``Dbar_exp`` is the mean and ``sigma_exp`` the standard deviation (``ddof=0``)
    of the reference values
    (:data:`mfwater.algo_mfda.problem.REFERENCE_DIFFUSION_COEFFICIENTS`).
    Terms independent of ``D`` are dropped, so only
    differences of this function are meaningful. For ``t_l = C_l = 0`` it is a
    Gaussian in ``D`` around ``Dbar_exp`` with standard deviation ``sigma_exp``,
    so ``log L_l(D) - log L_l(Dbar_exp) = -(D - Dbar_exp)^2 / (2 sigma_exp^2)``.

    The standard deviation, not the standard error ``sigma_exp / sqrt(alpha)``,
    is the uncertainty of the mean. The 24 reference values come from different
    studies (21 from the compilation in Table I of Pruppacher 1972,
    doi 10.1063/1.1676831, and 3 from the 25 degC row of Table 1 of Holz et al.
    2000, doi 10.1039/B005319H) and differ systematically between studies. Their
    errors therefore do not average out as for independent measurements of one
    true value, and the standard error would understate the uncertainty.

    Parameters
    ----------
    input_val : float
        Simulated diffusion coefficient ``D`` of the level in 1e-9 m^2/s.
    likelihood_width : float
        Likelihood width ``t_l`` of the level in 1e-9 m^2/s (``>= 0``). There is no
        default. This is the width added to the likelihood, not the MD noise itself.
    fs_correction : float
        Finite-size correction ``C_l`` of the level in 1e-9 m^2/s, added to ``D``.

    Returns
    -------
    float
        The logarithmic likelihood (up to a constant).
    """
    reference_values = REFERENCE_DIFFUSION_COEFFICIENTS
    variance = reference_values.std() ** 2 + likelihood_width**2
    residual = reference_values.mean() - (input_val + fs_correction)
    return float(-(residual**2) / (2.0 * variance))


def log_prior(
    sample: np.ndarray,
    means: np.ndarray,
    kernel_noise: np.ndarray,
    free_mask: np.ndarray,
) -> float:
    """Logarithmic Gaussian prior ``pi_prior`` over the calibrated components.

    This is the logarithm of ``pi_prior`` of the SI: a product of Gaussians
    with the means ``mu_c`` and the standard deviations ``s_c``, taken over the
    calibrated components ``c`` only. The normalisation constants are
    included; they cancel in the acceptance ratio of :func:`chemical_mh`.

    Parameters
    ----------
    sample : np.ndarray
        Parameter sample.
    means : np.ndarray
        Prior means ``mu``.
    kernel_noise : np.ndarray
        Prior standard deviations ``s_c``.
    free_mask : np.ndarray
        Boolean mask of calibrated components (at least one ``True``, guaranteed
        by :class:`MFDAConfig`, from which :func:`chemical_mh` takes it).

    Returns
    -------
    float
        The logarithmic prior density.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    if not (sample.shape == means.shape == kernel_noise.shape == free_mask.shape):
        raise ValueError(
            f"sample {sample.shape}, means {means.shape}, kernel_noise "
            f"{kernel_noise.shape} and free_mask {free_mask.shape} must share one shape."
        )

    # Reduced parameter space: non-calibrated components are not random variables
    # (they are fixed at mu by construction), so they carry no prior density and
    # are excluded here instead of being treated as a Dirac measure.
    s = kernel_noise[free_mask]
    z = (sample[free_mask] - means[free_mask]) / s
    return float(np.sum(-0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * z**2))


def mfda_estimator(
    samples: list[np.ndarray], proposals: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Multilevel estimator ``theta_hat`` of the posterior mean.

    This is step 3 of ``MarkovChain`` (SI):

    ``theta_hat = sum_{i=1}^{eta-1} (1/K_i) sum_{j=1}^{K_i} (theta^i_j - theta'^i_j)
    + (1/K_eta) sum_{j=1}^{K_eta} theta^eta_j``

    ``theta^i_j`` is entry ``j`` of row ``i`` of ``X``, and ``theta'^i_j`` is the
    same entry of ``X'``, the proposal of the step that produced ``theta^i_j``.
    The code computes term ``i`` of the first sum as the mean of row ``i`` of
    ``X`` minus the mean of row ``i`` of ``X'``.

    The terms of the sum, which are returned as contributions, have no meaning
    of their own. Row ``i`` of ``X`` and row ``i - 1`` of ``X'`` come, for
    ``i >= 2``, from subchains that restart from the current sample of level
    ``i - 1``, so in general they are not samples of the posterior of level
    ``i``, and a single term is not the difference of two posterior means.

    Parameters
    ----------
    samples : list[np.ndarray]
        Row ``i`` of ``X`` at index ``i - 1``, shape ``(K_i, d)``.
    proposals : list[np.ndarray]
        Row ``i`` of ``X'`` at index ``i - 1``, shape ``(K_i, d)``; the entry of
        the coarsest level is ignored (may be empty).

    Returns
    -------
    tuple[np.ndarray, list[np.ndarray]]
        The estimator and the contribution of each level, that is, term ``i``
        of the sum. Level 1 (finest) is the first entry; the last entry is the
        mean of row ``eta`` of ``X``.

    Raises
    ------
    ValueError
        If a level has no samples or sample/proposal counts differ.
    """
    n_levels = len(samples)
    contributions: list[np.ndarray] = []
    for i in range(n_levels):
        if len(samples[i]) == 0:
            raise ValueError(f"No samples on level {i + 1}.")
        mean_x = np.mean(samples[i], axis=0)
        if i == n_levels - 1:
            contributions.append(mean_x)
        else:
            if len(proposals[i]) != len(samples[i]):
                raise ValueError(
                    f"Level {i + 1}: {len(samples[i])} samples but "
                    f"{len(proposals[i])} proposals."
                )
            contributions.append(mean_x - np.mean(proposals[i], axis=0))
    return np.sum(contributions, axis=0), contributions
