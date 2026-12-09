"""Public exports of the ``model-select`` algorithm (optimal model subset)."""

from .model_selection import get_ordered_index_combinations, select_optimal_models

__all__ = [
    "get_ordered_index_combinations",
    "select_optimal_models",
]
