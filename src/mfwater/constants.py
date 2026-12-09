"""Physical constants and reference data of MFWater.

Natural constants, the OPC3 water model parameters, the widths of the parameter noise of
the multifidelity setup, the OrthoBoXY box ratio and the experimental reference values
of the diffusion coefficient. Units are given in the comment of each constant.
"""

from __future__ import annotations

from typing import Final

import numpy as np

# natural constants
KJ2KCAL: Final[float] = 0.239006  # kcal per kJ (1 / 4.184, rounded)
NA: Final[float] = 6.022e23  # Avogadro constant in 1/mol (rounded)
K_B: Final[float] = 1.380649e-23  # Boltzmann constant in J/K (exact, SI 2019)
YEH_HUMMER_XI: Final[float] = (
    2.837297  # xi of a cubic periodic box (Yeh and Hummer 2004)
)

# OPC3 constants
WATER_MASS: Final[float] = 18.01528  # g/mol
WATER_DENSITY_298: Final[float] = 0.997  # g/cm^3 at 298 K and 1 atm
OPC3_CHARGE_O: Final[float] = -0.895200  # in e
OPC3_SIGMA_OO: Final[float] = 3.17427  # in Angstrom
OPC3_EPSILON_OO: Final[float] = 0.68369 * KJ2KCAL  # in kcal/mol

# Multifidelity settings: relative widths (standard deviation / mean) of the Gaussian
# noise on the parameters, see sampl_lj_params and sampl_partial_charges
NOISE_LJPARAMS: Final[float] = (
    1 / 300
)  # factor with which the mean value of the corresponding Gaussian to model the noise in LJ parameters is multiplied. 1/300 means that 99.7% of the samples are within +-1.0% of the values of the standard LJ parameters
NOISE_CHARGES: Final[float] = (
    1 / 50
)  # factor with which the mean value of the corresponding Gaussian to model the noise in the charges is multiplied.

# other
ORTHOBOXY_RATIO: Final[float] = 2.7933596497  # OrthoBoXY ratio of lz/lx = lz/ly

# Reference values for the target properties
TARGET_DIFFUSION_COEFFICIENT: Final[np.ndarray] = np.array(
    [
        2.64,  # from https://doi.org/10.1063/1.1676831, Table 1, at 298 K, in 10^-9 m^2/s
        2.43,
        2.04,
        2.09,
        2.64,
        2.66,
        2.34,
        2.44,
        2.5,
        2.57,
        2.13,
        2.35,
        2.44,
        2.45,
        2.27,
        2.25,
        2.25,
        2.51,
        2.34,
        2.57,
        2.590,  # up to here all from the above reference,
        2.299,  # from https://doi.org/10.1039/B005319H, Table 1, at 298 K, in 10^-9 m^2/s
        2.299,
        2.296,  # up to here all from the above reference.
    ],
    dtype=float,
)
