"""Gaussian random numbers that are identical on every platform.

Technical side. Every Gaussian draw of the package goes through
:func:`gaussian`, also where ``Generator.normal`` would do the same in exact
arithmetic, so that sampled parameters, proposals and dummy values are the same
on every platform and machine.

The reason is a difference in rounding. ``numpy.random.Generator.normal``
computes ``loc + scale * z`` inside NumPy's C code, and on some builds (the
macOS arm64 wheels, and in general any build that may use fused multiply-add
instructions, such as ``-march=native`` builds or aarch64) the compiler turns
this expression into a fused multiply-add, which rounds once instead of twice.
The result then differs in the last bit from the result of the standard NumPy
builds for Linux x86_64 (PyPI wheels, conda-forge). How often this happens
depends on ``loc`` and ``scale``; for the draws of this package it ranges from
about 0.1 % to a few percent of the draws. The MFDA cache key is the exact
float64 value of ``theta``, so a one-bit difference in a proposal changes cache
directories, seeds and the path of a chain. :func:`gaussian` draws ``z`` with
``Generator.standard_normal`` and forms ``loc + scale * z`` with separate NumPy
multiply and add operations, which are rounded the same way by every IEEE 754
platform. This gives the bits of the standard Linux x86_64 builds everywhere.
``test/test_mfda/test_platform_independence.py`` checks the function bit for
bit and fails if a call of ``.normal(`` appears anywhere else in ``src/``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def gaussian(
    rng: np.random.Generator,
    loc: float | npt.NDArray[np.float64],
    scale: float | npt.NDArray[np.float64],
    size: int | tuple[int, ...] | None = None,
) -> npt.NDArray[np.float64]:
    """Draw from ``N(loc, scale**2)`` with the same bits on every platform.

    The function consumes the same standard normal numbers from ``rng`` as
    ``rng.normal(loc, scale, size)``, in the same order, so it replaces that
    call without changing the random stream.

    Parameters
    ----------
    rng : np.random.Generator
        Random number generator.
    loc : float or np.ndarray
        Mean of the distribution.
    scale : float or np.ndarray
        Standard deviation of the distribution, broadcastable against ``loc``.
    size : int or tuple of int, optional
        Shape of the output. Default: the broadcast shape of ``loc`` and
        ``scale``, as for ``Generator.normal``.

    Returns
    -------
    np.ndarray
        ``loc + scale * z`` with ``z`` from ``rng.standard_normal``; a 0-d
        value for scalar ``loc`` and ``scale`` without ``size``.
    """
    shape = (
        np.broadcast_shapes(np.shape(loc), np.shape(scale)) if size is None else size
    )
    return loc + scale * rng.standard_normal(shape)
