"""Backward-compatible import path of :mod:`mfwater.md.forward_model`.

The implementation moved to the shared MD layer; everything is re-exported here.
"""

from ..md.dummy import DummyForwardModel, forward_model_dummy  # noqa: F401
from ..md.forward_model import ForwardModel  # noqa: F401
from ..md.keys import (  # noqa: F401
    MAX_SEED,
    _check_theta,
    _full_digest,
    derive_seeds,
    evaluation_key,
    key_hash,
)
