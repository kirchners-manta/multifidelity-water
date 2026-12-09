"""
Algorithm: Chemical Model
=========================

This package contains the legacy paper-I calibration steps ``chemmodel-prep`` (sample
parameters and set up the LAMMPS inputs) and ``chemmodel-post`` (read diffusion
coefficients and costs of the finished simulations).
"""

from .chemical_model import chemical_model_post, chemical_model_prep

__all__ = [
    "chemical_model_post",
    "chemical_model_prep",
]
