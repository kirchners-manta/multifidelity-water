"""Tests for replica seeds and the replica-averaging forward model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mfwater.md.forward_model import (
    MAX_SEED,
    DummyForwardModel,
    derive_seeds,
    evaluation_key,
    replica_seeds,
)

REF = Path(__file__).parent / "data" / "mfda_reference"
KEY_CASES = json.loads((REF / "keys.json").read_text())
THETA = np.array([0.1634, 3.17427, -0.8952])

#: Seeds of replicas 1 and 2 of the recorded keys (``keys.json``), computed once
#: by hand from SHA-256 of ``repr((*key, "replica", r))``. Caches of runs with
#: replicas depend on them: do not change them to make a failing test pass.
PINNED_REPLICA_SEEDS = {
    16: [(985144144, 602914001), (1250665900, 570699362)],
    32: [(357360677, 385161072), (2040098432, 541014772)],
    1024: [(10886471, 267062709), (1055809995, 1387223426)],
    256: [(1718095463, 1764698262), (958136847, 1304677477)],
}


# ------------------------------------------------------------------ the seeds
def test_replica_zero_has_no_explicit_seeds() -> None:
    # None selects the seeds derived from the key, as in a run without replicas
    assert replica_seeds(evaluation_key(64, THETA), 0) is None


@pytest.mark.parametrize("case", KEY_CASES, ids=lambda c: f"N{c['n']}")
def test_replica_seeds_match_pinned_values(case: dict[str, object]) -> None:
    key = evaluation_key(case["n"], np.array(case["theta"]))  # type: ignore[arg-type]
    seeds = [replica_seeds(key, r) for r in (1, 2)]
    assert seeds == PINNED_REPLICA_SEEDS[case["n"]]  # type: ignore[index]


def test_replica_seeds_are_distinct_valid_and_deterministic() -> None:
    key = evaluation_key(1024, THETA)
    seeds = [replica_seeds(key, r) for r in range(1, 33)]
    assert seeds == [replica_seeds(key, r) for r in range(1, 33)]
    # replica 0 uses the seeds derived from the key: they count as well
    every = [derive_seeds(key), *seeds]
    assert len(set(every)) == 33
    # no seed is shared between two replicas, neither for packmol nor for LAMMPS
    assert len({s[0] for s in every if s}) == 33
    assert len({s[1] for s in every if s}) == 33
    for pair in seeds:
        assert pair is not None
        assert all(isinstance(s, int) and 1 <= s <= MAX_SEED for s in pair)


def test_replica_seeds_depend_on_the_evaluation() -> None:
    a = replica_seeds(evaluation_key(64, THETA), 1)
    assert a != replica_seeds(evaluation_key(32, THETA), 1)
    assert a != replica_seeds(evaluation_key(64, THETA + 1e-9), 1)


# ------------------------------------------------------------------ the dummy
def test_dummy_accepts_explicit_seeds() -> None:
    model = DummyForwardModel()
    key = evaluation_key(64, THETA)
    s1, s2 = replica_seeds(key, 1), replica_seeds(key, 2)
    values = [model(64, THETA), model(64, THETA, seeds=s1), model(64, THETA, seeds=s2)]
    assert len(set(values)) == 3
    assert model(64, THETA, seeds=s1) == values[1]
    # the same seeds at other parameters give another value
    assert model(64, THETA + 1e-3, seeds=s1) != values[1]
    assert model(64, THETA, seeds=None) == values[0]
