"""Finite-size correction of the self-diffusion coefficient (Yeh and Hummer).

Problem data: mathematical input of the engine, not part of the sampler. This
module computes the corrections ``C_l`` of the SI. The sampler
(:mod:`.engine`) does not call it: the corrections are computed once per run
and enter the sampler as numbers in
:attr:`~.engine.MFDAConfig.fs_corrections`.

The formula is mathematics. The diffusion coefficient from a cubic periodic
box of side ``L_l`` underestimates the infinite-system value by
``C_l = xi k_B T / (6 pi eta_visc L_l)`` (Yeh and Hummer, J. Phys. Chem. B 108,
15873 (2004)). As in the SI, the viscosity is written ``eta_visc``, because
``eta`` is the number of levels. The MFDA likelihood adds ``C_l`` to the
simulated ``D`` of level ``l`` (see :func:`~.engine.log_likelihood`).

The module is not free of technical links, for three reasons:

* The temperature ``T = 298.15 K`` and the viscosity ``eta_visc = 0.89e-3 Pa s``
  are not defined here. They are read by position from the argument tuple of
  the msdiff call of paper I, ``("--hummer", "298.15", "0.89e-3", "0.0")``
  (:data:`mfwater.md.pipeline.PAPER_I_MSDIFF_ARGS`, entries 1 and 2), so that
  the correction and the MD analysis use the same two values. Both are
  constants, so ``C_l`` depends on the molecule number but not on the force
  field parameters.
* The box length ``L_l`` is taken from the function that also builds the
  simulation box (:func:`mfwater.md.system.calc_box_size`).
* :func:`resolve_fs_corrections` resolves the name given with the
  command-line option ``--fs-correction``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ..argparser import constants
from ..md.pipeline import PAPER_I_MSDIFF_ARGS
from ..md.system import calc_box_size

#: Accepted values of ``--fs-correction``.
FS_CORRECTIONS = ("yeh-hummer", "none")


def yeh_hummer_correction(n_molecules: int, orthoboxy: bool) -> float:
    """Return the correction ``C_l = xi k_B T / (6 pi eta_visc L_l)`` of one level.

    Parameters
    ----------
    n_molecules : int
        Number of molecules in the box.
    orthoboxy : bool
        ``True`` for the tetragonal OrthoBoXY box. OrthoBoXY corrects the finite
        size effect itself, so the correction is zero by construction.

    Returns
    -------
    float
        Correction in 1e-9 m^2/s (the unit of ``D`` in the likelihood).
    """
    if orthoboxy:
        return 0.0
    # same box as the MD code builds, so L cannot drift from the simulation
    length = calc_box_size(n_molecules, orthoboxy_shape=False)[0] * 1e-10  # m
    # arguments of the msdiff call: ("--hummer", T in K, eta_visc in Pa s, uncertainty)
    temperature = float(PAPER_I_MSDIFF_ARGS[1])
    viscosity = float(PAPER_I_MSDIFF_ARGS[2])
    corr = (
        constants.YEH_HUMMER_XI
        * constants.K_B
        * temperature
        / (6.0 * math.pi * viscosity * length)
    )
    return corr * 1e9  # m^2/s -> 1e-9 m^2/s


def resolve_fs_corrections(
    method: str, molecules: Sequence[int], orthoboxy: bool
) -> list[float]:
    """Return the corrections ``C_l`` of all levels for the chosen method.

    Parameters
    ----------
    method : str
        ``"yeh-hummer"`` or ``"none"``.
    molecules : Sequence[int]
        Molecule number per level.
    orthoboxy : bool
        Whether the boxes are tetragonal OrthoBoXY boxes.

    Returns
    -------
    list[float]
        One correction per level in 1e-9 m^2/s (all zero for ``"none"``).

    Raises
    ------
    ValueError
        If ``method`` is unknown.
    """
    if method == "none":
        return [0.0] * len(molecules)
    if method == "yeh-hummer":
        return [yeh_hummer_correction(int(n), orthoboxy) for n in molecules]
    raise ValueError(
        f"Unknown --fs-correction '{method}', choose from {list(FS_CORRECTIONS)}."
    )
