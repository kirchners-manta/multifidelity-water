"""
Algorithm: Generate Input
=========================

This module contains functionality for generating input files (.hdf5) for the MF-Water program.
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
