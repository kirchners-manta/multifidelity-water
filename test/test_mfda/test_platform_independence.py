"""The Gaussian draws of the MFDA sampler and the dummy model are platform independent.

``numpy.random.Generator.normal`` computes ``loc + scale * z`` in C, and on some
platforms (macOS arm64) the compiler turns this into a fused multiply-add,
which rounds once instead of twice. The result then differs in the last bit
in about one draw in a hundred. Because the cache key of an evaluation is the
exact float64 value of ``theta``, such a difference changes cache directories,
seeds and the path of the chain. The code therefore forms ``loc + scale * z``
explicitly from ``Generator.standard_normal``. These tests compare with that
explicit form bit for bit: on macOS arm64 they fail if a site goes back to
``Generator.normal``.
"""

from __future__ import annotations

import numpy as np

from mfwater import constants
from mfwater.algo_mfda.engine import proposal_kernel
from mfwater.algo_mfda.problem import FREE_MASKS, PRIOR_MEANS, PRIOR_WIDTHS
from mfwater.md.dummy import DummyForwardModel
from mfwater.md.keys import derive_seeds, evaluation_key, key_hash

#: Number of draws; with a fused multiply-add about 1 to 3 % of them differ
#: in the last bit, so a regression shows up with near certainty.
N_DRAWS = 2000


def test_proposal_kernel_is_explicit_multiply_add() -> None:
    mask = np.array(FREE_MASKS["lj"])  # one fixed component: it must stay exact
    rng = np.random.default_rng(11)
    got = np.array(
        [proposal_kernel(PRIOR_MEANS, PRIOR_WIDTHS, rng, mask) for _ in range(N_DRAWS)]
    )
    ref_rng = np.random.default_rng(11)
    z = ref_rng.standard_normal((N_DRAWS, int(mask.sum())))
    expected = np.tile(PRIOR_MEANS, (N_DRAWS, 1))
    expected[:, mask] = PRIOR_MEANS[mask] + PRIOR_WIDTHS[mask] * z
    # bitwise: the values become cache keys (float.hex), so one ulp matters
    assert np.array_equal(got, expected)
    # the same number of draws is consumed as with Generator.normal
    assert rng.random() == ref_rng.random()


def test_dummy_model_is_explicit_multiply_add() -> None:
    model = DummyForwardModel()
    loc_per_n = {
        n: constants.TARGET_DIFFUSION_COEFFICIENT.mean() * (np.log2(n) / 10)
        for n in (16, 32, 64)
    }
    scale = constants.TARGET_DIFFUSION_COEFFICIENT.std()
    thetas = PRIOR_MEANS + PRIOR_WIDTHS * np.random.default_rng(3).standard_normal(
        (N_DRAWS, 3)
    )
    for i, theta in enumerate(thetas):
        n = (16, 32, 64)[i % 3]
        key = evaluation_key(n, theta)
        z = np.random.default_rng(derive_seeds(key)[0]).standard_normal()
        # bitwise: D is stored in the cache and compared exactly by the regression test
        assert model(n, theta) == loc_per_n[n] + scale * z
        seeds = (i + 1, 2 * i + 1)
        key = evaluation_key(n, theta, seeds=seeds)
        z = np.random.default_rng(int(key_hash(key), 16)).standard_normal()
        assert model(n, theta, seeds=seeds) == loc_per_n[n] + scale * z
