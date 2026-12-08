"""Cheap stand-in for the MD forward model.

Technical side. The dummy model replaces the molecular dynamics simulation in
tests and trial runs (``--forward-model dummy``). It is no physical model: its
value is a random number that is fixed by ``(N, theta)``.
"""

from __future__ import annotations

import numpy as np

from ..argparser import constants
from .keys import derive_seeds, evaluation_key, key_hash


class DummyForwardModel:
    """Cheap stand-in for the MD forward model, deterministic in ``(N, theta)``.

    The output is drawn from a normal distribution with the standard deviation
    of the experimental reference values and the mean
    ``mean(reference values) * log2(N) / 10``, which depends on ``N`` like the
    dummy of the first implementation. The generator is seeded from the hash of
    the evaluation key, so the same ``(N, theta)`` always gives the same value
    without caching. Explicit seeds (replicas) give further values with the
    same distribution.
    """

    def __call__(
        self,
        n_molecules: int,
        theta: np.ndarray,
        seeds: tuple[int, int] | None = None,
    ) -> float:
        """Evaluate the dummy model.

        Parameters
        ----------
        n_molecules : int
            Number of molecules in the system.
        theta : np.ndarray
            Parameters ``(epsilon_OO, sigma_OO, q_O)``.
        seeds : tuple[int, int] | None, optional
            Explicit ``(packmol_seed, velocity_seed)`` of a replica. Default:
            the value of the first version of the dummy, which depends on
            ``(N, theta)`` only.

        Returns
        -------
        float
            Dummy diffusion coefficient in 1e-9 m^2/s.

        Raises
        ------
        ValueError
            If ``theta`` or ``seeds`` are invalid
            (:func:`mfwater.md.keys.evaluation_key`).
        """
        key = evaluation_key(n_molecules, theta, seeds=seeds)
        if seeds is None:
            rng = np.random.default_rng(derive_seeds(key)[0])
        else:
            # the hash of the extended key: the value then depends on the
            # seeds and on (N, theta), not on the seeds alone
            rng = np.random.default_rng(int(key_hash(key), 16))
        return float(
            rng.normal(
                loc=constants.TARGET_DIFFUSION_COEFFICIENT.mean()
                * (np.log2(n_molecules) / 10),
                scale=constants.TARGET_DIFFUSION_COEFFICIENT.std(),
            )
        )


def forward_model_dummy(n_molecules: int, parameters: np.ndarray) -> float:
    """Dummy forward model (thin wrapper around :class:`DummyForwardModel`).

    Kept for backward compatibility with code that imports it.

    Parameters
    ----------
    n_molecules : int
        Number of molecules in the system for the given fidelity level.
    parameters : np.ndarray
        Parameter sample ``(epsilon_OO, sigma_OO, q_O)``.

    Returns
    -------
    float
        Dummy diffusion coefficient in 1e-9 m^2/s, deterministic in the input.
    """
    return DummyForwardModel()(n_molecules, parameters)
