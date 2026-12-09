"""Problem data of the calibration: reference values, prior and parameter subsets.

Problem data: mathematical input of the engine, not part of the sampler. The
SI lists the quantities that are fixed for a given calibration and therefore
not passed between the algorithms. The numbers among them that do not depend
on the command line are collected here, so that the sampler (:mod:`.engine`)
and the code that builds its configuration (:mod:`.arguments`) read them from
one place. The values themselves are defined in :mod:`mfwater.constants`,
which the paper-I part of the package uses as well.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt

from .. import constants

#: The ``alpha = 24`` experimental reference values ``D^exp_h`` of the
#: self-diffusion coefficient of water at 25 degC in 1e-9 m^2/s. The likelihood
#: uses their mean ``Dbar_exp`` and their standard deviation ``sigma_exp``
#: (see :func:`.engine.log_likelihood`). This is the array object of
#: ``constants.TARGET_DIFFUSION_COEFFICIENT`` itself, not a copy, and it is
#: writable.
REFERENCE_DIFFUSION_COEFFICIENTS: Final[npt.NDArray[np.float64]] = (
    constants.TARGET_DIFFUSION_COEFFICIENT
)

#: Prior mean ``mu = (eps_OO, sigma_OO, q_O)``: the OPC3 parameters in kcal/mol,
#: Angstrom and e. Components that are not calibrated stay at this value.
PRIOR_MEANS: Final[npt.NDArray[np.float64]] = np.array(
    [constants.OPC3_EPSILON_OO, constants.OPC3_SIGMA_OO, constants.OPC3_CHARGE_O]
)

#: Standard deviations ``s = (s_eps, s_sigma, s_q)`` shared by the prior and the
#: proposal kernel (``Sigma = diag(s**2)``): 1/300 of the OPC3 value for the
#: Lennard-Jones parameters and 1/50 of ``|q_O|`` for the charge.
PRIOR_WIDTHS: Final[npt.NDArray[np.float64]] = np.array(
    [
        constants.OPC3_EPSILON_OO * constants.NOISE_LJPARAMS,
        constants.OPC3_SIGMA_OO * constants.NOISE_LJPARAMS,
        abs(constants.OPC3_CHARGE_O) * constants.NOISE_CHARGES,
    ]
)

# the two prior arrays are shared by all callers; they are made read-only so
# that no caller can change the prior (the reference values above are not)
PRIOR_MEANS.setflags(write=False)
PRIOR_WIDTHS.setflags(write=False)

#: Components of ``theta = (eps_OO, sigma_OO, q_O)`` that are calibrated for each
#: choice of ``--params``.
FREE_MASKS: Final[dict[str, tuple[bool, bool, bool]]] = {
    "lj": (True, True, False),
    "q": (False, False, True),
    "lj-q": (True, True, True),
}
