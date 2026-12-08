"""Backward-compatible import path of the forward-model names of :mod:`mfwater.md`.

Technical side, no logic. The implementation moved to the shared MD layer
(:mod:`mfwater.md.forward_model` for the interface, :mod:`mfwater.md.keys` for
keys and seeds, :mod:`mfwater.md.dummy` for the dummy model); everything is
re-exported here. The package itself does not import this module.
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
