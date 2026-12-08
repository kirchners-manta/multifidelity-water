"""Compare the samples of the MFDA sampler with a posterior known in closed form.

The existing tests of the sampler check shapes, bookkeeping and one recorded
run. None of them compares sampled values with a distribution that is known
independently of the code. This module does.

Set-up
------
Only the charge ``q_O`` is calibrated (``params="q"``). The forward model is
linear in ``q_O`` on every level ``k``,

``D_k(q) = a_k + b_k (q - mu)``,

with a different offset ``a_k`` and slope ``b_k`` on every level (the slope of
the coarsest level even has the opposite sign) and without noise. The
likelihood of level ``k`` is

``L_k(q) = exp(-(Dbar_exp - (D_k(q) + C_k))^2 / (2 (sigma_exp^2 + t_k^2)))``

and the prior is ``N(mu, s^2)``. Here ``Dbar_exp`` and ``sigma_exp`` are the mean
and the standard deviation of the reference values, ``C_k`` is the
finite-size correction and ``t_k`` the likelihood width of level ``k``. With
``x = q - mu``, ``v_k = sigma_exp^2 + t_k^2`` and ``r_k = Dbar_exp - a_k - C_k``
the posterior of level ``k`` is proportional to
``exp(-(r_k - b_k x)^2 / (2 v_k) - x^2 / (2 s^2))``, a Gaussian with

``precision = b_k^2 / v_k + 1 / s^2``, ``mean = mu + b_k r_k / (v_k precision)``,
``sd = 1 / sqrt(precision)``.

The sampler targets the posterior of level 1, whatever the coarse levels
are: delayed acceptance corrects the coarse proposals with the ratio of the
fine and coarse likelihoods. The coarse levels here have other slopes and
offsets on purpose, so a sampler that confuses the levels or drops the
correction gives a different mean or width. All numbers of the derivation come
from the same constants that build the configuration, not from a recorded run.

Statistics
----------
Several independent chains with fixed seeds are run once and shared by all
tests of the module. The mean and the standard deviation of the finest-level
samples are computed per chain; the standard error of their average over the
chains is the spread between the chains divided by the square root of the
number of chains. This is correct although the samples inside a chain are
correlated, because the chains are independent. A test fails if the deviation
from the exact value exceeds ``TOLERANCE_SE`` standard errors. With the fixed
seeds the outcome is deterministic. The standard error of the mean is about
0.04 posterior standard deviations, so a shift of the mean by about 0.15
posterior standard deviations is detected, and a change of the width by about
3 %. The sizes are stated in units of the posterior width because the width
is the natural scale of the parameter.

A fourth test runs the coarsest-level Metropolis-Hastings chain alone and
compares its samples with the exact posterior of that level, because the
delayed-acceptance correction can hide errors of the coarse chain from the
finest-level test.

Two further tests check a property that does not involve the posterior: a
proposal of level ``k`` is the state of a subchain on level ``k + 1`` with a
uniformly chosen position, and the subchain states of all steps are the
samples of level ``k + 1``. Hence the mean of the proposals of level ``k``
equals the mean of the samples of level ``k + 1``. A sampler that never or
always picks the last subchain state breaks this equality, although it stays a
valid delayed-acceptance scheme with the correct posterior.
"""

from __future__ import annotations

import numpy as np
import pytest

from mfwater.algo_mfda.arguments import make_config
from mfwater.algo_mfda.engine import ChainResult, ChainState, chemical_mh, run_chain
from mfwater.algo_mfda.problem import (
    PRIOR_MEANS,
    PRIOR_WIDTHS,
    REFERENCE_DIFFUSION_COEFFICIENTS,
)

# Index of the calibrated component q_O in the parameter vector (eps, sigma, q).
Q = 2

MOLECULES = (64, 32, 16)
SUBCHAIN_LENGTHS = (2, 2)
LIKELIHOOD_WIDTHS = (0.0, 0.10, 0.25)
FS_CORRECTIONS = (0.05, 0.10, 0.20)

# Offsets and slopes (1e-9 m^2/s and 1e-9 m^2/s per e) of the forward model.
OFFSETS = {64: 2.10, 32: 2.60, 16: 1.80}
SLOPES = {64: 12.0, 32: 9.0, 16: -14.0}

N_CHAINS = 16
CHAIN_LENGTH = 3000
BURN_IN = 50
SEED = 18
TOLERANCE_SE = 4.0
COARSE_CHAINS = 8
COARSE_LENGTH = 20000
COARSE_BURN_IN = 500

PRIOR_MEAN = float(PRIOR_MEANS[Q])
PRIOR_SD = float(PRIOR_WIDTHS[Q])


def forward(n_molecules: int, theta: np.ndarray) -> float:
    """Linear, noise-free forward model ``D_k(q) = a_k + b_k (q - mu)``.

    Parameters
    ----------
    n_molecules : int
        Number of molecules; it selects the level.
    theta : np.ndarray
        Parameter vector ``(eps_OO, sigma_OO, q_O)``.

    Returns
    -------
    float
        Diffusion coefficient in 1e-9 m^2/s.
    """
    return OFFSETS[n_molecules] + SLOPES[n_molecules] * (theta[Q] - PRIOR_MEAN)


def exact_posterior(level: int) -> tuple[float, float]:
    """Mean and standard deviation of the exact posterior of ``q_O`` on a level.

    The derivation is in the module docstring. It uses the same constants as
    the configuration of the chains.

    Parameters
    ----------
    level : int
        Level (1-based, 1 is the finest).

    Returns
    -------
    tuple[float, float]
        Posterior mean and standard deviation of ``q_O``.
    """
    n = MOLECULES[level - 1]
    variance = (
        REFERENCE_DIFFUSION_COEFFICIENTS.std() ** 2 + LIKELIHOOD_WIDTHS[level - 1] ** 2
    )
    residual = (
        REFERENCE_DIFFUSION_COEFFICIENTS.mean() - OFFSETS[n] - FS_CORRECTIONS[level - 1]
    )
    precision = SLOPES[n] ** 2 / variance + 1.0 / PRIOR_SD**2
    mean = PRIOR_MEAN + SLOPES[n] * residual / (variance * precision)
    return float(mean), float(1.0 / np.sqrt(precision))


@pytest.fixture(scope="module")
def chains() -> list[ChainResult]:
    """Independent chains with fixed seeds, run once for the whole module.

    Returns
    -------
    list[ChainResult]
        ``N_CHAINS`` results; the generator of chain ``c`` is seeded with
        ``[SEED, c]``.
    """
    config = make_config(
        MOLECULES,
        SUBCHAIN_LENGTHS,
        "q",
        CHAIN_LENGTH,
        BURN_IN,
        likelihood_widths=LIKELIHOOD_WIDTHS,
        fs_corrections=FS_CORRECTIONS,
    )
    return [
        run_chain(config, forward, np.random.default_rng([SEED, c]), SEED)
        for c in range(N_CHAINS)
    ]


def standard_error(per_chain: np.ndarray) -> float:
    """Standard error of the average of one number per independent chain.

    Parameters
    ----------
    per_chain : np.ndarray
        One value per chain.

    Returns
    -------
    float
        Spread between the chains divided by the square root of their number.
    """
    return float(per_chain.std(ddof=1) / np.sqrt(per_chain.size))


def test_finest_level_mean_matches_exact_posterior(chains: list[ChainResult]) -> None:
    """The mean of the finest-level samples equals the exact posterior mean."""
    exact_mean, _ = exact_posterior(1)
    means = np.array([r.samples[0][:, Q].mean() for r in chains])
    assert abs(means.mean() - exact_mean) < TOLERANCE_SE * standard_error(means)


def test_finest_level_sd_matches_exact_posterior(chains: list[ChainResult]) -> None:
    """The standard deviation of the finest-level samples equals the exact one."""
    _, exact_sd = exact_posterior(1)
    sds = np.array([r.samples[0][:, Q].std() for r in chains])
    assert abs(sds.mean() - exact_sd) < TOLERANCE_SE * standard_error(sds)


def test_tolerance_is_small_against_posterior_width(chains: list[ChainResult]) -> None:
    """The statistical error is small enough for the tests above to be sensitive.

    This guards the tolerance itself: if the chains became too short or too
    few, the two comparisons above would pass for large errors.
    """
    _, exact_sd = exact_posterior(1)
    means = np.array([r.samples[0][:, Q].mean() for r in chains])
    sds = np.array([r.samples[0][:, Q].std() for r in chains])
    assert TOLERANCE_SE * standard_error(means) < 0.10 * exact_sd
    assert TOLERANCE_SE * standard_error(sds) < 0.07 * exact_sd


@pytest.mark.parametrize("level", [1, 2])
def test_proposal_mean_equals_next_coarser_sample_mean(
    chains: list[ChainResult], level: int
) -> None:
    """The proposals of a level have the mean of the samples of the next level.

    Every proposal is a uniformly chosen state of a subchain, and the samples
    of the next coarser level are all subchain states. A position that is
    never or always chosen breaks the equality.

    Parameters
    ----------
    chains : list[ChainResult]
        The shared chains.
    level : int
        Finer level of the pair (1-based).
    """
    differences = np.array(
        [
            r.proposals[level - 1][:, Q].mean() - r.samples[level][:, Q].mean()
            for r in chains
        ]
    )
    assert abs(differences.mean()) < TOLERANCE_SE * standard_error(differences)


def test_coarsest_level_chain_matches_exact_posterior() -> None:
    """The Metropolis-Hastings chain of the coarsest level targets its own posterior.

    The chain is run alone, without delayed acceptance, from the prior mean.
    Its target is the posterior of the coarsest level, which differs from that
    of the finest level. The test therefore sees errors of the prior, the
    Metropolis-Hastings ratio and the bookkeeping of the current sample that
    the delayed-acceptance step can partly compensate.
    """
    level = len(MOLECULES)
    config = make_config(
        MOLECULES,
        SUBCHAIN_LENGTHS,
        "q",
        1,
        0,
        likelihood_widths=LIKELIHOOD_WIDTHS,
        fs_corrections=FS_CORRECTIONS,
    )
    means = np.empty(COARSE_CHAINS)
    sds = np.empty(COARSE_CHAINS)
    for c in range(COARSE_CHAINS):
        state = ChainState.empty(config.n_levels)
        rng = np.random.default_rng([SEED, 1000 + c])
        subchain = chemical_mh(
            config.means, level, COARSE_LENGTH, config, state, forward, rng
        )
        q = np.array(subchain)[COARSE_BURN_IN:, Q]
        means[c], sds[c] = q.mean(), q.std()
    exact_mean, exact_sd = exact_posterior(level)
    assert abs(means.mean() - exact_mean) < TOLERANCE_SE * standard_error(means)
    assert abs(sds.mean() - exact_sd) < TOLERANCE_SE * standard_error(sds)


def current_before_step(chain: ChainResult, level: int, step: int) -> np.ndarray:
    """Current sample of a step on a level, reconstructed from the stored samples.

    The first step of a subchain starts from the current sample of the step on
    the finer level that runs the subchain; every other step starts from the
    sample of the step before it.

    Parameters
    ----------
    chain : ChainResult
        Result of one chain.
    level : int
        Level (1-based) of the step.
    step : int
        Index of the step among the stored samples of the level, at least 1
        (the current sample of step 0 is not stored).

    Returns
    -------
    np.ndarray
        The sample that the step started from.
    """
    if level == 1:
        return chain.samples[0][step - 1]
    n_sub = len(chain.samples[level - 1]) // len(chain.samples[level - 2])
    if step % n_sub == 0:
        return current_before_step(chain, level - 1, step // n_sub)
    return chain.samples[level - 1][step - 1]


@pytest.mark.parametrize("level", [1, 2])
def test_subchain_starts_from_current_sample(
    chains: list[ChainResult], level: int
) -> None:
    """The first state of a subchain is the current sample or a new value.

    A subchain that starts from the current sample either rejects its first
    move and repeats the current sample, or accepts it and holds a new
    continuous value. It never repeats the last state of the previous subchain
    unless that state is the current sample. A subchain that continues from
    the last state of the previous one violates this whenever its first move
    is rejected.

    Parameters
    ----------
    chains : list[ChainResult]
        The shared chains.
    level : int
        Level (1-based) of the steps that run the subchains.
    """
    violations = 0
    for chain in chains:
        coarse = chain.samples[level]
        n_sub = len(coarse) // len(chain.samples[level - 1])
        for step in range(1, len(chain.samples[level - 1])):
            first = coarse[step * n_sub]
            previous_last = coarse[step * n_sub - 1]
            current = current_before_step(chain, level, step)
            if np.array_equal(first, previous_last) and not np.array_equal(
                first, current
            ):
                violations += 1
    assert violations == 0
