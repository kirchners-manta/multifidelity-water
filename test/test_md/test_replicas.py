"""Tests for replica seeds and the replica-averaging forward model."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mfwater.md.cache import CachedForwardModel
from mfwater.md.dummy import DummyForwardModel
from mfwater.md.keys import (
    MAX_SEED,
    derive_seeds,
    evaluation_key,
    replica_seeds,
)
from mfwater.md.pipeline import MDForwardModel
from mfwater.md.replicas import ReplicatedForwardModel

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


# ------------------------------------------------- the replica-averaging model
Seeds = tuple[int, int] | None


def value_of(seeds: Seeds) -> float:
    """Value of the fake models: distinct for every replica."""
    return 1.0 if seeds is None else 2.0 + (seeds[1] % 1000) / 1000.0


class Recording:
    """Fake forward model whose value depends on the seeds; records its calls.

    Parameters
    ----------
    calls : list
        Shared list receiving ``(n, seeds)`` of every call (of all instances).
    barrier : threading.Barrier | None
        If given, every call waits until ``barrier.parties`` calls are active
        at the same time. Replicas that run one after the other never get
        there, the barrier then breaks and the call raises.
    fail_seeds : set
        Seeds for which the call raises immediately.
    """

    def __init__(
        self,
        calls: list[tuple[int, Seeds]],
        barrier: threading.Barrier | None = None,
        fail_seeds: set[Seeds] | None = None,
    ) -> None:
        self.calls = calls
        self.barrier = barrier
        self.fail_seeds = fail_seeds or set()
        self.last_cost: dict[str, Any] | None = None
        self.last_attempt_dir: Path | None = None

    def __call__(self, n: int, theta: np.ndarray, seeds: Seeds = None) -> float:
        self.calls.append((n, seeds))
        if seeds in self.fail_seeds:
            raise RuntimeError(f"interrupted replica with seeds {seeds}")
        # per-call state like MDForwardModel: set early, read by the cache
        # after the call returned
        self.last_cost = {"cpu_time_s": value_of(seeds)}
        self.last_attempt_dir = Path(f"attempt_of_{value_of(seeds)}")
        if self.barrier is not None:
            self.barrier.wait(timeout=10)
        else:
            time.sleep(0.05)  # a failing replica must not stop the others
        return value_of(seeds)


def results(cache: Path, n: int) -> list[dict[str, Any]]:
    """Return the content of all result files of one level."""
    return [json.loads(p.read_text()) for p in cache.glob(f"N{n}/*/result.json")]


def expected_seeds(n: int, n_replicas: int) -> list[Seeds]:
    """Seeds of the replicas of ``(n, THETA)``, replica 0 first."""
    key = evaluation_key(n, THETA)
    return [replica_seeds(key, r) for r in range(n_replicas)]


def test_single_replica_is_the_plain_cached_evaluation(tmp_path: Path) -> None:
    calls: list[tuple[int, Seeds]] = []
    forward = ReplicatedForwardModel(lambda: Recording(calls), tmp_path)
    plain = CachedForwardModel(Recording([]), tmp_path / "other")
    assert forward(64, THETA) == 1.0
    assert calls == [(64, None)]
    assert len(forward.lanes) == 1
    # same directory name and key as without replicas
    (entry,) = forward.entry_dirs(64, THETA)
    assert entry.name == plain.entry_dir(64, THETA).name
    (result,) = results(tmp_path, 64)
    assert result["key"] == list(evaluation_key(64, THETA))


@pytest.mark.parametrize("case", KEY_CASES, ids=lambda c: f"N{c['n']}")
def test_replica_zero_uses_the_recorded_cache_directory(
    tmp_path: Path, case: dict[str, Any]
) -> None:
    n, theta = case["n"], np.array(case["theta"])
    forward = ReplicatedForwardModel(lambda: MDForwardModel(tmp_path), tmp_path, {n: 3})
    entries = forward.entry_dirs(n, theta)
    assert entries[0] == tmp_path / f"N{n}" / case["hash"]
    assert len({e.name for e in entries}) == 3
    assert forward.replica_seeds(n, theta) == [None, *PINNED_REPLICA_SEEDS[n]]


def test_value_is_the_mean_of_the_replicas(tmp_path: Path) -> None:
    calls: list[tuple[int, Seeds]] = []
    forward = ReplicatedForwardModel(lambda: Recording(calls), tmp_path, {64: 4, 32: 1})
    seeds = expected_seeds(64, 4)
    values = [value_of(s) for s in seeds]
    assert len(set(values)) == 4  # the fake resolves the replicas
    assert forward(64, THETA) == pytest.approx(sum(values) / 4, rel=1e-15)
    assert sorted(calls, key=str) == sorted([(64, s) for s in seeds], key=str)
    # one cache entry per replica, each with its own value and seeds
    stored = results(tmp_path, 64)
    assert sorted(r["D"] for r in stored) == sorted(values)
    assert len({(r["seeds"]["packmol"], r["seeds"]["velocity"]) for r in stored}) == 4
    # a level with one replica is not averaged
    assert forward(32, THETA) == 1.0
    assert len(results(tmp_path, 32)) == 1


def test_more_replicas_reuse_the_entries_of_fewer(tmp_path: Path) -> None:
    calls: list[tuple[int, Seeds]] = []
    ReplicatedForwardModel(lambda: Recording(calls), tmp_path, {64: 1})(64, THETA)
    ReplicatedForwardModel(lambda: Recording(calls), tmp_path, {64: 2})(64, THETA)
    assert len(calls) == 2
    before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("N64/*/result.json")}
    del calls[:]
    forward = ReplicatedForwardModel(lambda: Recording(calls), tmp_path, {64: 4})
    seeds = expected_seeds(64, 4)
    assert forward(64, THETA) == pytest.approx(sum(value_of(s) for s in seeds) / 4)
    # only replicas 2 and 3 are new; the old result files are untouched
    assert sorted(calls) == sorted((64, s) for s in seeds[2:])
    assert (forward.n_hits, forward.n_computed) == (2, 2)
    for path, mtime in before.items():
        assert path.stat().st_mtime_ns == mtime


def test_replicas_run_concurrently(tmp_path: Path) -> None:
    # every call blocks until four calls are active: sequential replicas would
    # break the barrier (BrokenBarrierError after the timeout)
    barrier = threading.Barrier(4)
    forward = ReplicatedForwardModel(lambda: Recording([], barrier), tmp_path, {64: 4})
    forward(64, THETA)
    assert not barrier.broken
    assert forward.n_computed == 4


def test_per_call_state_of_replicas_does_not_mix(tmp_path: Path) -> None:
    # all four replicas have set their state before the first one returns
    barrier = threading.Barrier(4)
    forward = ReplicatedForwardModel(lambda: Recording([], barrier), tmp_path, {64: 4})
    forward(64, THETA)
    stored = results(tmp_path, 64)
    assert len(stored) == 4
    for r in stored:
        # cost and attempt directory written by the replica that produced D
        assert r["cpu_time_s"] == r["D"]
        assert r["attempt_dir"] == f"attempt_of_{r['D']}"
    assert len({id(lane.model) for lane in forward.lanes}) == 4


def test_restart_computes_only_the_missing_replicas(tmp_path: Path) -> None:
    seeds = expected_seeds(64, 4)
    calls: list[tuple[int, Seeds]] = []
    broken = ReplicatedForwardModel(
        lambda: Recording(calls, fail_seeds={seeds[2]}), tmp_path, {64: 4}
    )
    with pytest.raises(RuntimeError, match="interrupted replica"):
        broken(64, THETA)
    # the replicas that were running finished and are kept
    assert sorted(r["D"] for r in results(tmp_path, 64)) == sorted(
        value_of(s) for r, s in enumerate(seeds) if r != 2
    )
    assert broken.n_computed == 3

    del calls[:]
    forward = ReplicatedForwardModel(lambda: Recording(calls), tmp_path, {64: 4})
    assert forward(64, THETA) == pytest.approx(sum(value_of(s) for s in seeds) / 4)
    assert calls == [(64, seeds[2])]
    assert (forward.n_hits, forward.n_computed) == (3, 1)


def test_counters_count_every_replica(tmp_path: Path) -> None:
    forward = ReplicatedForwardModel(lambda: Recording([]), tmp_path, {64: 3})
    forward(64, THETA)
    assert (forward.n_hits, forward.n_computed) == (0, 3)
    forward(64, THETA)  # from the memo
    assert (forward.n_hits, forward.n_computed) == (3, 3)
    forward(32, THETA)  # one replica
    assert (forward.n_hits, forward.n_computed) == (3, 4)
    # a new object reads the results from disk
    again = ReplicatedForwardModel(lambda: Recording([]), tmp_path, {64: 3})
    again(64, THETA)
    assert (again.n_hits, again.n_computed) == (3, 0)


def test_lookup_of_the_cache_does_not_compute(tmp_path: Path) -> None:
    calls: list[tuple[int, Seeds]] = []
    cached = CachedForwardModel(Recording(calls), tmp_path)
    assert cached.lookup(64, THETA) is None
    assert (calls, cached.n_hits, cached.n_computed) == ([], 0, 0)
    assert cached(64, THETA) == 1.0
    assert cached.lookup(64, THETA) == 1.0
    assert (cached.n_hits, cached.n_computed) == (1, 1)
    # from disk, with explicit seeds
    seeds = (11, 12)
    cached(64, THETA, seeds=seeds)
    fresh = CachedForwardModel(Recording(calls), tmp_path)
    assert fresh.lookup(64, THETA, seeds) == value_of(seeds)
    assert fresh.lookup(64, THETA, (13, 14)) is None
    assert (fresh.n_hits, fresh.n_computed) == (1, 0)
