"""Gaussian draws of the package are platform independent.

``numpy.random.Generator.normal`` computes ``loc + scale * z`` in C. On some
NumPy builds (the macOS arm64 wheels, and builds that may use fused
multiply-add instructions, such as ``-march=native`` builds or aarch64) this
becomes a fused multiply-add, which rounds once instead of twice; the result
then differs in the last bit from that of the standard Linux x86_64 builds
(PyPI wheels, conda-forge). Depending on ``loc`` and ``scale`` this concerns
from about 0.1 % to a few percent of the draws. Because the MFDA cache key holds
the exact float64 value of ``theta``, such a difference changes cache
directories, seeds and the path of a chain. All draws therefore go through
:func:`mfwater.random_draws.gaussian`, which forms ``loc + scale * z``
explicitly.

The tests below compare the function and its users with that explicit form bit
for bit. On the standard Linux x86_64 builds ``Generator.normal`` gives the
same bits, so a return to it would pass the comparisons there. The source
check :func:`test_no_normal_call_in_src` catches such a return on every
platform.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from mfwater import constants
from mfwater.algo_chemical_model.chemical_model import (
    sampl_lj_params,
    sampl_partial_charges,
)
from mfwater.algo_mfda.engine import proposal_kernel
from mfwater.algo_mfda.problem import FREE_MASKS, PRIOR_MEANS, PRIOR_WIDTHS
from mfwater.md.dummy import DummyForwardModel
from mfwater.md.keys import derive_seeds, evaluation_key, key_hash
from mfwater.random_draws import gaussian

#: Number of draws per test. On a build with fused multiply-add, between about
#: 0.1 % and a few percent of them differ in the last bit, so a regression shows
#: up with near certainty on such a build.
N_DRAWS = 2000

SRC = Path(__file__).resolve().parents[2] / "src" / "mfwater"


@pytest.mark.parametrize(
    ("loc", "scale", "size"),
    [
        (PRIOR_MEANS, PRIOR_WIDTHS, (N_DRAWS, 3)),
        (constants.OPC3_CHARGE_O, 0.018, N_DRAWS),
        (np.full(N_DRAWS, 3.17), np.full(N_DRAWS, 0.0106), None),
        (1.3, 0.25, None),
    ],
    ids=["broadcast-size", "scalar-size", "array-no-size", "scalar-no-size"],
)
def test_gaussian_is_explicit_multiply_add(
    loc: float | np.ndarray,
    scale: float | np.ndarray,
    size: int | tuple[int, ...] | None,
) -> None:
    rng = np.random.default_rng(11)
    got = gaussian(rng, loc, scale, size)
    ref_rng = np.random.default_rng(11)
    shape = (
        np.broadcast_shapes(np.shape(loc), np.shape(scale)) if size is None else size
    )
    expected = loc + scale * ref_rng.standard_normal(shape)
    # bitwise: the values become cache keys (float.hex), so one ulp matters
    assert got.shape == np.shape(expected)
    assert np.array_equal(got, expected)
    # the same standard normal numbers are consumed as by Generator.normal
    assert rng.random() == ref_rng.random()
    assert np.shape(got) == np.shape(np.random.default_rng(11).normal(loc, scale, size))


def test_no_normal_call_in_src() -> None:
    # A call of any ``.normal(`` (Generator.normal, np.random.normal) would bring
    # back the platform-dependent rounding; mentions in comments and docstrings
    # are allowed, so the source is parsed instead of searched as text.
    calls = []
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "normal"
            ):
                calls.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert not calls, f"use mfwater.random_draws.gaussian instead of .normal(: {calls}"


def test_proposal_kernel_uses_gaussian() -> None:
    mask = np.array(FREE_MASKS["q"])  # two fixed components: they must stay exact
    rng = np.random.default_rng(11)
    got = np.array(
        [proposal_kernel(PRIOR_MEANS, PRIOR_WIDTHS, rng, mask) for _ in range(N_DRAWS)]
    )
    ref_rng = np.random.default_rng(11)
    z = ref_rng.standard_normal((N_DRAWS, int(mask.sum())))
    expected = np.tile(PRIOR_MEANS, (N_DRAWS, 1))
    expected[:, mask] = PRIOR_MEANS[mask] + PRIOR_WIDTHS[mask] * z
    assert np.array_equal(got, expected)  # bitwise, see above
    assert rng.random() == ref_rng.random()


def test_dummy_model_uses_gaussian() -> None:
    model = DummyForwardModel()
    scale = constants.TARGET_DIFFUSION_COEFFICIENT.std()
    thetas = PRIOR_MEANS + PRIOR_WIDTHS * np.random.default_rng(3).standard_normal(
        (N_DRAWS, 3)
    )
    for i, theta in enumerate(thetas):
        n = (16, 32, 64)[i % 3]
        loc = constants.TARGET_DIFFUSION_COEFFICIENT.mean() * (np.log2(n) / 10)
        key = evaluation_key(n, theta)
        z = np.random.default_rng(derive_seeds(key)[0]).standard_normal()
        # bitwise: D is stored in the cache and compared exactly by the regression test
        assert model(n, theta) == loc + scale * z
        seeds = (i + 1, 2 * i + 1)
        key = evaluation_key(n, theta, seeds=seeds)
        z = np.random.default_rng(int(key_hash(key), 16)).standard_normal()
        assert model(n, theta, seeds=seeds) == loc + scale * z


def test_chemical_model_samplers_use_gaussian() -> None:
    noise = 1 / 50
    rng = np.random.default_rng(5)
    lj = sampl_lj_params(np.zeros((2, N_DRAWS), dtype=np.float32), noise, rng)
    q = sampl_partial_charges(np.zeros((2, N_DRAWS), dtype=np.float32), noise, rng)
    ref_rng = np.random.default_rng(5)
    z = ref_rng.standard_normal((3, N_DRAWS))
    eps = constants.OPC3_EPSILON_OO + constants.OPC3_EPSILON_OO * noise * z[0]
    sig = constants.OPC3_SIGMA_OO + constants.OPC3_SIGMA_OO * noise * z[1]
    q_o = constants.OPC3_CHARGE_O + abs(constants.OPC3_CHARGE_O) * noise * z[2]
    # bitwise after the same cast to float32 as in the samplers
    assert np.array_equal(lj, np.array([eps, sig], dtype=np.float32))
    assert np.array_equal(q[0], q_o.astype(np.float32))
    assert rng.random() == ref_rng.random()
