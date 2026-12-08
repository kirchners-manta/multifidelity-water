"""Backward-compatible import path of :mod:`mfwater.md.cache`.

Technical side, no logic. The implementation moved to the shared MD layer;
everything is re-exported here. The package itself does not import this module.
``os`` is imported because tests patch ``mfwater.algo_mfda.cache.os.replace``
(the same module object that :mod:`mfwater.md.cache` uses).
"""

import os  # noqa: F401

from ..md.cache import D_UNIT, CachedForwardModel  # noqa: F401
