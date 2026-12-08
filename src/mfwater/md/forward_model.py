"""Interface between the sampling algorithm and the forward model.

Engine side. This module is everything the multifidelity sampler
(:mod:`mfwater.algo_mfda.engine`) knows about the forward model: a callable
that maps a number of molecules ``N`` and a parameter vector
``theta = (epsilon_OO, sigma_OO, q_O)`` (kcal/mol, Angstrom, e) to the
self-diffusion coefficient ``D_N(theta)`` in units of 1e-9 m^2/s. It
corresponds to the algorithm ``ForwardModelEval`` of the SI.

The sampler relies on one property of the callable: a repeated call with the
same ``(N, theta)`` returns the same value. The SI states this as "the diffusion
coefficient of a given N and theta is computed only once and reused". How this
is achieved is not visible here. The implementations live on the technical
side:

* :class:`mfwater.md.pipeline.MDForwardModel` runs one molecular dynamics
  simulation and its analysis (the four steps of ``ForwardModelEval``).
* :class:`mfwater.md.cache.CachedForwardModel` stores every result on disk and
  returns the stored value on a repeated call.
* :class:`mfwater.md.replicas.ReplicatedForwardModel` returns the mean over
  several independent simulations of the same ``(N, theta)``.
* :class:`mfwater.md.dummy.DummyForwardModel` is a cheap stand-in for tests.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ForwardModel(Protocol):
    """Callable interface of all forward models (SI: ``ForwardModelEval``).

    The sampling algorithm only relies on this protocol. Any callable with
    this signature can be passed to the sampler, also a plain function.
    """

    # positional-only, so that plain functions with other parameter names also match
    def __call__(self, n_molecules: int, theta: np.ndarray, /) -> float:
        """Return the diffusion coefficient ``D_N(theta)``.

        Parameters
        ----------
        n_molecules : int
            Number of molecules ``N`` in the system.
        theta : np.ndarray
            Parameters ``(epsilon_OO, sigma_OO, q_O)`` in kcal/mol, Angstrom, e.

        Returns
        -------
        float
            Diffusion coefficient in 1e-9 m^2/s. The same ``(N, theta)`` must
            always give the same value.
        """
        ...  # pragma: no cover
