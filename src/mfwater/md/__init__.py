"""Shared MD layer: forward model, evaluation cache and MD pipeline.

Used by the MFDA algorithm (``algo_mfda``) and by the MFMC forward pipeline
(``algo_mfmc_run``). The modules
``mfwater.algo_mfda.{forward_model,cache,md_pipeline}`` re-export the names
defined here, so that older import paths keep working.

The sampling algorithm of ``algo_mfda`` sees this package through one
interface only:

``forward_model.py``
    Engine side. The interface ``ForwardModel``: a callable
    ``forward(N, theta) -> D`` (SI: ``ForwardModelEval``).

Everything else is the technical side, which implements this callable:

``pipeline.py``
    ``MDForwardModel``: one evaluation with fftool, packmol, LAMMPS, TRAVIS and
    msdiff, including the restart of an interrupted simulation.
``protocol.py``
    Run lengths, output intervals and analysis settings of an evaluation.
``system.py``
    Box size and number of CPUs for a number of molecules.
``lammps_log.py``
    Computational cost of a simulation, read from the LAMMPS log.
``keys.py``
    Identity of an evaluation: key, hash (directory name) and seeds.
``cache.py``
    ``CachedForwardModel``: stores every result on disk and returns the stored
    value on a repeated call.
``replicas.py``
    ``ReplicatedForwardModel``: mean over several independent simulations of
    the same ``(N, theta)``, run at the same time.
``dummy.py``
    ``DummyForwardModel``: a cheap stand-in without simulation.
``pool.py``
    Runs many evaluations concurrently and across several jobs. Used by
    ``mfmc-run`` only.

In a ``markov-chain`` run the callable given to the sampler is a
``ReplicatedForwardModel``, which holds one ``CachedForwardModel`` per replica,
each around an ``MDForwardModel`` or a ``DummyForwardModel``.
"""

from .cache import CachedForwardModel
from .dummy import DummyForwardModel
from .forward_model import ForwardModel
from .keys import derive_seeds, evaluation_key, key_hash, replica_seeds
from .lammps_log import LammpsCost, parse_lammps_log
from .pipeline import MDForwardModel
from .pool import PoolResult, PoolStatus, Task, run_pool
from .protocol import (
    MFDA_PROTOCOL,
    PAPER1_EXACT_PROTOCOL,
    PAPER1_PROTOCOL,
    PROTOCOLS,
    MDProtocol,
    get_protocol,
)
from .replicas import ReplicatedForwardModel
from .system import calc_box_size, calc_cpus

__all__ = [
    "CachedForwardModel",
    "DummyForwardModel",
    "ForwardModel",
    "LammpsCost",
    "MDProtocol",
    "MFDA_PROTOCOL",
    "PAPER1_EXACT_PROTOCOL",
    "PAPER1_PROTOCOL",
    "PROTOCOLS",
    "PoolResult",
    "PoolStatus",
    "ReplicatedForwardModel",
    "Task",
    "run_pool",
    "MDForwardModel",
    "calc_box_size",
    "calc_cpus",
    "derive_seeds",
    "evaluation_key",
    "get_protocol",
    "key_hash",
    "parse_lammps_log",
    "replica_seeds",
]
