"""Shared MD layer: forward model, evaluation cache and MD pipeline.

Used by the MFDA algorithm (``algo_mfda``) and by the MFMC forward pipeline.
The modules ``mfwater.algo_mfda.{forward_model,cache,md_pipeline}`` re-export
the names defined here, so that older import paths keep working.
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
