"""
Algorithm: Generate Input
=========================

This package contains the generation (``build``) and validation of the HDF5 input files
of the legacy paper-I algorithms and the helpers that read their model groups in a
defined order.
"""

from .default_input import build_default_input, check_input_file
from .models_io import attr_array, model_groups, models_by_rho

__all__ = [
    "attr_array",
    "build_default_input",
    "check_input_file",
    "model_groups",
    "models_by_rho",
]
