"""Regression test: an MFDA run with one replica per level must not change.

``data/replica_reference/dummy_run.json`` was recorded from the code *before*
replicas were introduced (commit ``recorded_from_commit`` in the file): a run
of two chains with the dummy forward model. It holds, per chain, the SHA-256 of
the bytes of every dataset of ``chain_{c}.hdf5`` and, per cache entry, the
directory name (``N{n}/{key_hash}``), the key, the seeds and ``D``.

The file was regenerated once, for ``ALGORITHM_VERSION`` 5, because the likelihood
now uses the standard deviation of the reference values instead of the standard
error (key ``regenerated_for``). It was rewritten with ``run_summary`` below from
the same arguments and seed; with the old variance ``sigma_exp^2 / alpha`` in
``log_likelihood`` the new code reproduces the old file bit for bit.

The file was re-recorded once more, with ``run_summary`` from the same
arguments and seed (key ``rerecorded_for``), because the test had never passed
on Linux. The old file was recorded on macOS arm64. There,
``numpy.random.Generator.normal`` computes ``loc + scale * z`` with a fused
multiply-add, which rounds once instead of twice. Depending on ``loc`` and
``scale``, from about 0.1 % to a few percent of the draws therefore differ in
the last bit from the same draws on Linux x86_64 with the standard NumPy builds
(PyPI wheels, conda-forge). Because the cache key holds the exact value of
``theta``, such a difference changes cache directories, seeds and the path of
the chain. The code now forms ``loc + scale * z`` explicitly from
``Generator.standard_normal`` (:func:`mfwater.random_draws.gaussian`, tested in
``test_platform_independence.py``), which gives the bits of these Linux builds
on every platform. The new file therefore holds the values that these builds
produced before the change; its combined estimator equals that of the failing
Linux CI runs bit for bit. Caches and run directories made with these builds
stay valid. Those made before the change on macOS arm64, or with any other
build that used a fused multiply-add (for example a ``-march=native`` build or
one for aarch64), do not.

These two cases are the only exceptions. Do not regenerate the file to make a
failing test pass: a failure means that existing caches, manifests or running
chains would be invalidated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from mfwater.algo_mfda.run_manager import markov_chain_eval
from mfwater.argparser import parser

REF = json.loads(
    (
        Path(__file__).parent / "data" / "replica_reference" / "dummy_run.json"
    ).read_text()
)


def run_summary(workdir: Path) -> dict[str, Any]:
    """Collect the same quantities as the recorded reference from a run directory.

    Parameters
    ----------
    workdir : Path
        Run directory of a finished run with two chains.

    Returns
    -------
    dict
        ``combined_estimator`` and ``chains`` in the layout of the reference.
    """
    chains = []
    for c in range(2):
        with h5py.File(workdir / f"chain_{c:03d}.hdf5", "r") as f:
            datasets = {
                k: hashlib.sha256(np.asarray(f[k]).tobytes()).hexdigest()
                for k in sorted(f)
            }
            estimator = [float(x).hex() for x in np.asarray(f["estimator"])]
        entries = []
        cache = workdir / "cache" / f"chain_{c:03d}"
        for path in sorted(cache.glob("N*/*/result.json")):
            result = json.loads(path.read_text())
            entries.append(
                {
                    "dir": f"{path.parent.parent.name}/{path.parent.name}",
                    "D": float(result["D"]).hex(),
                    "key": result["key"],
                    "seeds": result["seeds"],
                }
            )
        chains.append(
            {"datasets": datasets, "estimator": estimator, "entries": entries}
        )
    with h5py.File(workdir / "default.hdf5", "r") as f:
        combined = [float(x).hex() for x in np.asarray(f["estimator"])]
    return {"combined_estimator": combined, "chains": chains}


@pytest.mark.parametrize(
    "extra", [[], ["--replicas", "1", "1", "1"]], ids=["no-option", "one-replica"]
)
def test_run_without_replicas_matches_recorded_run(
    tmp_path: Path, extra: list[str]
) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(
        parser().parse_args(
            [*REF["argv"], "--forward-model", "dummy", "--workdir", str(wd), *extra]
        )
    )
    new = run_summary(wd)
    assert new["combined_estimator"] == REF["combined_estimator"]
    for c, (chain, ref) in enumerate(zip(new["chains"], REF["chains"], strict=True)):
        assert chain["datasets"] == ref["datasets"], f"chain {c}"
        assert chain["estimator"] == ref["estimator"], f"chain {c}"
        # same cache directories, keys, seeds and values: old caches stay valid
        assert chain["entries"] == ref["entries"], f"chain {c}"
