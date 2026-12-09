"""
Pure multifidelity Monte Carlo (MFMC) mathematics.

This module contains the numerics of the MFMC framework of paper I (Froembgen et al.,
J. Chem. Phys. 164, 024504 (2026)) and its Supporting Information (SI), Algorithms 2-4.
The MFMC scheme is based on the work of Peherstorfer et al.,
https://doi.org/10.1137/15M1046472.
It operates on plain NumPy ``float64`` arrays only: there is no HDF5 access and no other
I/O, so it can be used by the legacy command line algorithms as well as by automated
workflows. The functions trust their callers: arguments are assumed to match the type
hints and the conventions below, and data are converted to ``float64`` where they are
read. The only runtime checks guard against silently wrong results caused by a too small
budget or too few samples.

Conventions
-----------
* All per-model arrays are in *model order*: index 0 is the high-fidelity model, so
  ``sigma[0]``, ``rho[0]`` (which is exactly 1) and ``w[0]`` belong to the same model. All
  per-model arrays passed to one function must use the **same** order. Mixing orders
  (e.g. standard deviations in name order, correlations in rho order) silently produces
  wrong control-variate coefficients.
* ``rho[i]`` is the correlation coefficient of model ``i`` with the high-fidelity model,
  ``sigma[i]`` the standard deviation (``ddof = 0``, as in SI Algorithm 2), and ``w[i]``
  the cost of one evaluation of model ``i``. Budgets are in the same unit as ``w``.
* The ordering required by the allocation, the RMSE and gamma is
  ``rho[0]**2 > rho[1]**2 > ... > rho[-1]**2``. :func:`select_models` accepts any
  input order and returns the selected indices in this ordering; the other functions
  expect it.
* With ``rho[eta] := 0`` for the (non-existing) model after the last one, the
  differences ``delta_i = rho[i]**2 - rho[i+1]**2`` appear in all formulas.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def _rho_differences(rho: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Compute ``rho[i]**2 - rho[i+1]**2`` with ``rho[eta] = 0``.

    Parameters
    ----------
    rho : numpy.ndarray
        Correlation coefficients in model order.

    Returns
    -------
    numpy.ndarray
        The differences ``delta_i`` (SI Algorithms 3 and 4).
    """
    r2 = np.concatenate((rho**2, [0.0]))
    return r2[:-1] - r2[1:]


def model_statistics(
    D: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute mean, standard deviation and correlation with the high-fidelity model.

    Implements SI Algorithm 2 (lines 6-10). Standard deviation and correlation use
    ``ddof = 0``, i.e. a division by ``m`` and not ``m - 1``.

    Parameters
    ----------
    D : numpy.ndarray
        Model evaluations of shape ``(eta, m)`` as ``float64``. Row 0 is the
        high-fidelity model. All models share the same ``m`` samples (sample ``j`` of
        each model was computed with the same parameters and seeds). Data stored in
        lower precision must be converted where they are read, so that the statistics
        are computed in double precision.

    Returns
    -------
    mean : numpy.ndarray
        Monte Carlo estimates per model, shape ``(eta,)``.
    std : numpy.ndarray
        Standard deviations (``ddof = 0``), shape ``(eta,)``.
    rho : numpy.ndarray
        Correlation coefficients with model 0, shape ``(eta,)``; ``rho[0]`` is set to
        exactly 1.
    """
    mean = D.mean(axis=1)
    centered = D - mean[:, None]
    std = np.sqrt(np.mean(centered**2, axis=1))
    rho = np.mean(centered * centered[0], axis=1) / (std * std[0])
    # The computed self-correlation differs from 1 by rounding in about half of the
    # cases. Paper-I files store exactly 1.0, so set it to be reproducible.
    rho[0] = 1.0
    return mean, std, rho


def select_models(
    sigma1: float, rho: npt.NDArray[np.float64], w: npt.NDArray[np.float64]
) -> tuple[tuple[int, ...], float]:
    """
    Select the optimal subset of models (SI Algorithm 3).

    All subsets that contain the high-fidelity model (index 0) are enumerated. A subset is
    admissible if, in the ordering by decreasing ``rho**2``,
    ``w[i-1] * delta[i] > w[i] * delta[i-1]`` holds for all its members ``i >= 2``
    (``delta_i = rho_i**2 - rho_{i+1}**2``, ``rho_{eta+1} = 0``). The admissible subset
    with the smallest MSE ``v = sigma1**2 / w1 * (sum_i sqrt(w_i delta_i))**2`` wins.

    Tie-breaking (deterministic): the high-fidelity model is always first; remaining
    models are sorted by decreasing ``rho**2`` and, for equal ``rho**2``, by increasing
    input index. Subsets are enumerated by increasing size and, within one size, in
    lexicographic order of their positions in that ordering. A subset replaces the
    current best only if its MSE is *strictly* smaller, so among equal-MSE subsets the
    first enumerated one (the smaller, then the lexicographically earlier one) is kept.
    The search starts from the high-fidelity model alone with ``v* = sigma1**2``.

    Parameters
    ----------
    sigma1 : float
        Standard deviation of the high-fidelity model.
    rho : numpy.ndarray
        Correlation coefficients with the high-fidelity model, shape ``(eta,)``, in any
        order but with ``rho[0] = 1``.
    w : numpy.ndarray
        Cost per evaluation of each model, shape ``(eta,)``, same order as ``rho``.

    Returns
    -------
    indices : tuple of int
        Indices into the *input* arrays of the selected models, in the ordering by
        decreasing ``rho**2`` (starts with 0).
    v_star : float
        MSE of the selected set at a budget equal to the cost of one high-fidelity
        evaluation, ``p = w[0]``. For a budget ``p`` multiply by ``w[0] / p``.
    """
    eta = rho.size
    # Stable sort on -rho**2: equal values keep increasing input index.
    rest = sorted(range(1, eta), key=lambda i: (-(rho[i] ** 2), i))
    order = [0] + rest

    best: tuple[int, ...] = (0,)
    v_star = float(sigma1**2)

    # Enumerate subsets of positions 1..eta-1 by increasing size (lexicographic within).
    for size in range(1, eta):
        for combo in itertools.combinations(range(1, eta), size):
            positions = (0,) + combo
            idx = [order[p] for p in positions]
            ww = w[idx]
            delta = _rho_differences(rho[idx])

            # Cost/correlation admissibility condition (SI Alg. 3 line 7).
            admissible = all(
                ww[i - 1] * delta[i] > ww[i] * delta[i - 1] for i in range(1, len(idx))
            )
            if not admissible:
                continue

            v_m = float(sigma1**2 / ww[0] * np.sum(np.sqrt(ww * delta)) ** 2)
            if v_m < v_star:
                best = tuple(idx)
                v_star = v_m

    return best, v_star


class BudgetTooSmallError(ValueError):
    """The budget does not allow one evaluation of the high-fidelity model."""


def allocate(
    rho: npt.NDArray[np.float64], w: npt.NDArray[np.float64], budget: float
) -> tuple[npt.NDArray[np.int64], float]:
    """
    Compute the optimal number of evaluations per model (SI Algorithm 4, lines 1-14).

    With ``u_i = sqrt(w_1 delta_i / (w_i delta_1))``, the high-fidelity model is
    evaluated ``m_1 = budget / (w . u)`` times and model ``i`` ``m_i = m_1 u_i`` times;
    all values are rounded down. ``m_i`` is the *total* number of evaluations of model
    ``i`` (the samples of model ``i-1`` are a subset of those of model ``i``).

    Parameters
    ----------
    rho : numpy.ndarray
        Correlation coefficients of the *selected* models, shape ``(eta,)``, ordered by
        strictly decreasing ``rho**2`` with ``rho[0] = 1`` (see :func:`select_models`).
    w : numpy.ndarray
        Cost per evaluation of the selected models, same order.
    budget : float
        Computational budget in the unit of ``w``.

    Returns
    -------
    m_star : numpy.ndarray
        Integer evaluations per model, shape ``(eta,)``, ``m_star[0] >= 1``. They are
        non-decreasing for models returned by :func:`select_models`.
    unspent : float
        Budget not used because of rounding down, ``budget - sum(m_star * w)``.

    Raises
    ------
    BudgetTooSmallError
        If ``floor(m_1) = 0``. The message states the minimal budget required for one
        high-fidelity evaluation. This is a subclass of ``ValueError``.
    """
    delta = _rho_differences(rho)

    # Same operation order as the legacy eval-estimator so that the floor() of a
    # value that is an exact integer in theory gives the same result.
    ratio = delta / w
    u = np.sqrt(ratio / ratio[0])
    cost_per_hf = float(np.dot(w, u))
    m1 = budget / cost_per_hf
    # The budget comes from the user. With m_1 = 0 the estimator would be NaN (mean of an
    # empty sample), so fail here and state the minimal budget instead.
    if np.floor(m1) < 1:
        raise BudgetTooSmallError(
            f"Budget {budget:g} is too small: the high-fidelity model must be evaluated "
            f"at least once. A budget of at least {cost_per_hf:.6g} is needed for "
            f"these models."
        )
    m_star = np.floor(np.concatenate(([m1], u[1:] * m1))).astype(np.int64)
    unspent = float(budget - np.dot(m_star, w))
    return m_star, unspent


def control_variates(
    rho: npt.NDArray[np.float64], sigma: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Compute the control-variate coefficients ``alpha_i = rho_i * sigma_1 / sigma_i``.

    This is the corrected form of SI Algorithm 4 line 17. Both inputs must be in the
    **same** model order (index 0 = high fidelity). The legacy eval-estimator paired
    standard deviations in name order with correlations in rho order, which is only
    correct if both orders coincide.

    Parameters
    ----------
    rho : numpy.ndarray
        Correlation coefficients with the high-fidelity model, ``rho[0] = 1``.
    sigma : numpy.ndarray
        Standard deviations, same order and length as ``rho``.

    Returns
    -------
    numpy.ndarray
        Coefficients ``alpha``; ``alpha[0] = 1``.
    """
    # Same operation order as the legacy code, (rho / sigma) * sigma_1, for bitwise
    # reproducibility of stored values.
    return (rho / sigma) * sigma[0]


def mfmc_estimate(
    samples: Sequence[npt.NDArray[np.float64]],
    m_star: npt.NDArray[np.int64],
    alpha: npt.NDArray[np.float64],
) -> float:
    """
    Compute the MFMC estimator (Eq. 19, SI Algorithm 4 line 20).

    ``s = mean(f_1[:m_1]) + sum_{i>=2} alpha_i * (mean(f_i[:m_i]) - mean(f_i[:m_{i-1}]))``.
    Model ``i`` uses its first ``m_i`` samples, the subtracted mean uses the first
    ``m_{i-1}`` samples of the same model, i.e. the samples it shares with model ``i-1``.
    Samples beyond ``m_i`` are ignored.

    Parameters
    ----------
    samples : sequence of numpy.ndarray
        ``float64`` evaluations per model in model order; ``samples[i]`` has at least
        ``m_star[i]`` entries.
    m_star : numpy.ndarray
        Integer evaluations per model, non-decreasing with ``m_star[0] >= 1``.
    alpha : numpy.ndarray
        Control-variate coefficients, see :func:`control_variates`.

    Returns
    -------
    float
        The MFMC estimate.

    Raises
    ------
    ValueError
        If a model has fewer samples than ``m_star`` requires.
    """
    for i, (s, m) in enumerate(zip(samples, m_star, strict=True)):
        # Slicing [:m] of a shorter array would silently average fewer samples.
        if s.size < m:
            raise ValueError(f"Model {i} needs {int(m)} samples but provides {s.size}.")

    estimate = float(np.mean(samples[0][: m_star[0]]))
    for i in range(1, m_star.size):
        mean_own = np.mean(samples[i][: m_star[i]])
        # Same samples that model i-1 used: this is what makes the term a control variate.
        mean_shared = np.mean(samples[i][: m_star[i - 1]])
        estimate += float(alpha[i] * (mean_own - mean_shared))
    return estimate


def _sum_sqrt_wdelta(rho: npt.NDArray[np.float64], w: npt.NDArray[np.float64]) -> float:
    """
    Compute ``sum_i sqrt(w_i * delta_i)`` for models ordered by decreasing ``rho**2``.

    Parameters
    ----------
    rho : numpy.ndarray
        Correlation coefficients, ``rho[0] = 1``, ordered by decreasing ``rho**2``.
    w : numpy.ndarray
        Costs per evaluation.

    Returns
    -------
    float
        The sum.
    """
    return float(np.sum(np.sqrt(w * _rho_differences(rho))))


def mfmc_rmse(
    sigma1: float,
    rho: npt.NDArray[np.float64],
    w: npt.NDArray[np.float64],
    budget: float,
) -> float:
    """
    Compute the RMSE of the optimal MFMC estimator (Eq. 20).

    ``RMSE = sigma1 / sqrt(budget) * sum_i sqrt(w_i * (rho_i**2 - rho_{i+1}**2))``.
    This is the continuous (non-rounded) optimum, as in the legacy ``mfmc`` algorithm.

    Parameters
    ----------
    sigma1 : float
        Standard deviation of the high-fidelity model.
    rho : numpy.ndarray
        Correlation coefficients of the selected models, ordered by decreasing
        ``rho**2``, ``rho[0] = 1``.
    w : numpy.ndarray
        Costs per evaluation, same order.
    budget : float
        Computational budget in the unit of ``w``.

    Returns
    -------
    float
        Root mean squared error of the estimator.
    """
    total = _sum_sqrt_wdelta(rho, w)
    return float(np.sqrt(sigma1**2 / budget * total**2))


def mc_rmse(sigma: float, w: float, budget: float) -> float:
    """
    Compute the RMSE of the plain Monte Carlo estimator of one model (Eq. 21).

    With ``budget / w`` evaluations, ``RMSE = sigma * sqrt(w / budget)``.

    Parameters
    ----------
    sigma : float
        Standard deviation of the model (the high-fidelity model for the comparison).
    w : float
        Cost per evaluation.
    budget : float
        Computational budget in the unit of ``w``.

    Returns
    -------
    float
        Root mean squared error of the MC estimator.
    """
    return float(sigma * np.sqrt(w / budget))


def gamma(rho: npt.NDArray[np.float64], w: npt.NDArray[np.float64]) -> float:
    """
    Compute the MSE ratio of the MFMC estimator to the high-fidelity MC estimator (Eq. 22).

    ``gamma = (sum_i sqrt(w_i * delta_i))**2 / w_1`` with
    ``delta_i = rho_i**2 - rho_{i+1}**2``. It is independent of the budget; ``gamma < 1``
    means the MFMC estimator is cheaper for equal accuracy. For the high-fidelity model
    alone ``gamma = 1``. This equals ``mfmc_rmse**2 / mc_rmse**2`` and ``v_star / sigma1**2``
    of :func:`select_models`.

    Parameters
    ----------
    rho : numpy.ndarray
        Correlation coefficients of the models, ordered by decreasing ``rho**2``,
        ``rho[0] = 1``.
    w : numpy.ndarray
        Costs per evaluation, same order.

    Returns
    -------
    float
        The ratio gamma.
    """
    return float(_sum_sqrt_wdelta(rho, w) ** 2 / w[0])
