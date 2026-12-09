"""Average the forward model over independent replicas that run concurrently.

Technical side. For the sampler the object defined here is the forward model
``forward(N, theta) -> D``; that the value is a mean over several simulations
is not visible to it.

One MD evaluation of ``(N, theta)`` gives a noisy diffusion coefficient. The
mean of ``R`` independent evaluations (replicas: same parameters, different
seeds) has a smaller noise: for independent runs of equal variance, the standard
deviation of the mean is smaller than that of one run by the factor
``sqrt(R)``. ``R`` is the number ``R_l`` of the SI for the level
with ``N_l = N``, and the mean is the last step of ``ForwardModelEval`` (SI).
The likelihood is unchanged and applied to the mean. The replicas ``R_l`` and
the likelihood widths ``t_l`` are independent settings, and neither is derived
from data.
:class:`ReplicatedForwardModel` returns this mean and runs the replicas at the
same time, so that they cost core-hours but little additional wall time.

Every replica is an ordinary cache entry of
:class:`~mfwater.md.cache.CachedForwardModel`: replica 0 is the evaluation
without replicas (same key, directory and seeds), replica ``r >= 1`` has the
explicit seeds of :func:`~mfwater.md.keys.replica_seeds`. The cache
stores the individual values; the mean is formed when the value is requested.

Concurrency: the replicas run in threads of the calling process. This is
sufficient because the MD forward model spends its time in external programs
(LAMMPS, TRAVIS, msdiff), which are child processes. TRAVIS and msdiff are
serial programs: every replica (and every chain) starts its own after its own
LAMMPS run has ended. The forward models keep
per-call state (cost, attempt directory, counters). Therefore every replica
index has its own forward model and its own cache object (a *lane*); replica
``r`` only ever uses lane ``r``, so two threads never share an object.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .cache import CachedForwardModel
from .forward_model import ForwardModel
from .keys import replica_seeds


class ReplicatedForwardModel:
    """Forward model that returns the mean over cached, concurrent replicas.

    Parameters
    ----------
    make_model : Callable[[], ForwardModel]
        Creates one uncached forward model. It is called once per lane, so that
        concurrent replicas do not share per-call state. The models must accept
        a ``seeds`` keyword argument if any level has more than one replica.
    cache_dir : str | Path
        Root directory of the cache, shared by all lanes.
    replicas : Mapping[int, int] | None, optional
        Number of replicas per number of molecules. Molecule numbers that are
        not listed use one replica. Default: one replica everywhere, which is
        the plain cached evaluation.

    Attributes
    ----------
    lanes : list[CachedForwardModel]
        One cached forward model per replica index; lane 0 serves replica 0.
    """

    def __init__(
        self,
        make_model: Callable[[], ForwardModel],
        cache_dir: str | Path,
        replicas: Mapping[int, int] | None = None,
    ) -> None:
        """Create one cached forward model (lane) per replica index.

        Parameters are described in the class docstring.
        """
        self.replicas = dict(replicas or {})
        n_lanes = max(self.replicas.values(), default=1)
        self.lanes = [
            CachedForwardModel(make_model(), cache_dir) for _ in range(n_lanes)
        ]

    @property
    def n_hits(self) -> int:
        """Number of replica evaluations answered from memo or disk.

        Returns
        -------
        int
            Sum of the hits of all lanes.
        """
        return sum(lane.n_hits for lane in self.lanes)

    @property
    def n_computed(self) -> int:
        """Number of replica evaluations computed by the wrapped models.

        Returns
        -------
        int
            Sum of the computed evaluations of all lanes.
        """
        return sum(lane.n_computed for lane in self.lanes)

    def replica_seeds(
        self, n_molecules: int, theta: np.ndarray
    ) -> list[tuple[int, int] | None]:
        """Return the seeds of all replicas of one evaluation.

        Parameters
        ----------
        n_molecules : int
            Number of molecules.
        theta : np.ndarray
            Parameters ``(epsilon_OO, sigma_OO, q_O)``.

        Returns
        -------
        list[tuple[int, int] | None]
            Explicit ``(packmol_seed, velocity_seed)`` per replica; None for
            replica 0, whose seeds are derived from the key.
        """
        key = self.lanes[0].make_key(n_molecules, theta)
        return [replica_seeds(key, r) for r in range(self.replicas.get(n_molecules, 1))]

    def entry_dirs(self, n_molecules: int, theta: np.ndarray) -> list[Path]:
        """Return the cache directories of all replicas of one evaluation.

        Parameters
        ----------
        n_molecules : int
            Number of molecules.
        theta : np.ndarray
            Parameters ``(epsilon_OO, sigma_OO, q_O)``.

        Returns
        -------
        list[Path]
            ``<cache_dir>/N{n}/{key_hash}`` per replica, replica 0 first.
        """
        return [
            self.lanes[0].entry_dir(n_molecules, theta, seeds)
            for seeds in self.replica_seeds(n_molecules, theta)
        ]

    def __call__(self, n_molecules: int, theta: np.ndarray) -> float:
        """Return the mean D over the replicas of ``(n_molecules, theta)``.

        Replicas without a result are computed concurrently; replicas with a
        result are read from the cache. If a replica fails, the others still
        finish and are cached, then the error is raised.

        Parameters
        ----------
        n_molecules : int
            Number of molecules.
        theta : np.ndarray
            Parameters ``(epsilon_OO, sigma_OO, q_O)``.

        Returns
        -------
        float
            Mean diffusion coefficient of the replicas in 1e-9 m^2/s. With one
            replica it is the value of the plain cached evaluation.

        Raises
        ------
        ValueError
            If a stored result is inconsistent.
        RuntimeError
            If a wrapped model fails or returns a non-finite value.
        """
        seeds = self.replica_seeds(n_molecules, theta)
        if len(seeds) == 1:
            # exactly the call of a run without replicas
            return self.lanes[0](n_molecules, theta)

        lanes = self.lanes[: len(seeds)]
        found = [
            lane.lookup(n_molecules, theta, s)
            for lane, s in zip(lanes, seeds, strict=True)
        ]
        missing = [r for r, value in enumerate(found) if value is None]
        computed: dict[int, float] = {}
        if len(missing) == 1:
            (r,) = missing
            computed[r] = lanes[r](n_molecules, theta, seeds[r])
        elif missing:
            with ThreadPoolExecutor(max_workers=len(missing)) as pool:
                futures = {
                    r: pool.submit(lanes[r], n_molecules, theta, seeds[r])
                    for r in missing
                }
            # leaving the block waited for all replicas; the first failure
            # (lowest replica index) is raised now
            computed = {r: future.result() for r, future in futures.items()}
        values = [computed[r] if d is None else d for r, d in enumerate(found)]
        # fsum: the correctly rounded sum, independent of the order
        return math.fsum(values) / len(values)
