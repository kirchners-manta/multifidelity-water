"""Tests of the per-level replica setting of an MFDA run (``--replicas``)."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import multiprocessing.forkserver
import os
import threading
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from mfwater.algo_mfda import run_manager
from mfwater.algo_mfda.arguments import build_config
from mfwater.algo_mfda.engine import run_chain
from mfwater.algo_mfda.run_manager import markov_chain_eval
from mfwater.argparser import parse_args, parser
from mfwater.md.dummy import DummyForwardModel
from mfwater.md.keys import evaluation_key, replica_seeds

from . import fake_md_tool

BASE = [
    "-a",
    "markov-chain",
    "--forward-model",
    "dummy",
    "--molecules",
    "64",
    "32",
    "16",
    "--mcchainlength",
    "8",
    "--mcsubchainlength",
    "2",
    "3",
    "--mcburnin",
    "2",
    "--params",
    "lj-q",
    "--likelihood-widths",
    "0.01",
    "0.02",
    "0.03",
    "--fs-correction",
    "yeh-hummer",
    "--seed",
    "7",
]
REPLICAS = {64: 3, 32: 1, 16: 2}
REPLICA_OPTION = ["--replicas", "3", "1", "2"]


def make_args(workdir: Path, *extra: str) -> argparse.Namespace:
    """Parse arguments for a run in ``workdir`` (later options override earlier)."""
    return parser().parse_args([*BASE, "--workdir", str(workdir), *extra])


def read_chain(workdir: Path, c: int = 0) -> dict[str, np.ndarray]:
    """Read all datasets of a chain file."""
    with h5py.File(workdir / f"chain_{c:03d}.hdf5", "r") as f:
        return {k: np.asarray(f[k]) for k in f}


def n_results(workdir: Path, n: int | str = "*", c: int = 0) -> int:
    """Count the cached evaluations of a chain, optionally of one level."""
    cache = workdir / "cache" / f"chain_{c:03d}"
    return len(list(cache.glob(f"N{n}/*/result.json")))


def _edit_manifest(wd: Path, **changes: object) -> None:
    """Modify entries of the manifest of ``wd`` (``None`` removes a key)."""
    path = wd / "manifest.json"
    data = json.loads(path.read_text())
    for k, v in changes.items():
        if v is None:
            data.pop(k)
        else:
            data[k] = v
    path.write_text(json.dumps(data))


# ------------------------------------------------------------- the setting
def test_default_is_one_replica_per_level() -> None:
    args = parser().parse_args(BASE)
    assert args.n_replicas is None
    assert build_config(args).replicas == (1, 1, 1)


def test_replicas_option_and_toml(tmp_path: Path) -> None:
    assert build_config(make_args(tmp_path, *REPLICA_OPTION)).replicas == (3, 1, 2)
    cfg = tmp_path / "run.toml"
    cfg.write_text(
        'forward-model = "dummy"\n'
        "molecules = [64, 32]\nlikelihood-widths = [0.0, 0.05]\n"
        'fs-correction = "none"\nreplicas = [4, 1]\n'
    )
    args = parse_args(parser(), ["-a", "markov-chain", "-c", str(cfg)])
    assert build_config(args).replicas == (4, 1)


def test_invalid_replicas_are_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # one value per level, no broadcasting of a single value
    for bad in (["4"], ["4", "1"], ["4", "1", "1", "1"]):
        with pytest.raises(ValueError, match="--replicas needs one value per level"):
            build_config(make_args(tmp_path, "--replicas", *bad))
    with pytest.raises(SystemExit):
        make_args(tmp_path, "--replicas", "0", "1", "1")
    assert "--replicas" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        make_args(tmp_path, "--replicas", "1.5", "1", "1")
    assert not (tmp_path / "manifest.json").exists()


# ------------------------------------------------------------- the manifest
def test_manifest_stores_replicas(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    _, settings, _ = run_manager.prepare_run(make_args(wd, *REPLICA_OPTION))
    stored = json.loads((wd / "manifest.json").read_text())
    assert stored["replicas"] == settings["replicas"] == [3, 1, 2]
    assert run_manager.config_from_settings(stored).replicas == (3, 1, 2)
    # the default is written out as well
    run_manager.prepare_run(make_args(tmp_path / "one"))
    stored = json.loads((tmp_path / "one" / "manifest.json").read_text())
    assert stored["replicas"] == [1, 1, 1]


def test_algorithm_version_covers_replicas_and_sd_likelihood() -> None:
    # version 5 = replicas option + standard deviation in the likelihood
    assert run_manager.ALGORITHM_VERSION == 5


@pytest.mark.parametrize(
    "first, second",
    [
        ([], REPLICA_OPTION),
        (REPLICA_OPTION, []),
        (REPLICA_OPTION, ["--replicas", "3", "1", "1"]),
    ],
    ids=["raise", "lower", "change"],
)
def test_restart_with_other_replicas_is_refused(
    tmp_path: Path, first: list[str], second: list[str]
) -> None:
    wd = tmp_path / "run"
    run_manager.prepare_run(make_args(wd, *first))
    manifest = (wd / "manifest.json").read_text()
    with pytest.raises(ValueError, match="differ from the manifest") as err:
        run_manager.prepare_run(make_args(wd, *second))
    assert "replicas: manifest has" in str(err.value)
    assert (wd / "manifest.json").read_text() == manifest


def test_manifest_without_replicas_counts_as_one_replica(tmp_path: Path) -> None:
    # a run directory written before the option existed
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    _edit_manifest(wd, replicas=None)
    for extra in ([], ["--replicas", "1", "1", "1"]):
        _, settings, restart = run_manager.prepare_run(
            make_args(wd, "-o", "other.hdf5", *extra)
        )
        assert restart and settings["replicas"] == [1, 1, 1]
    with pytest.raises(ValueError, match=r"replicas: manifest has \[1, 1, 1\]"):
        run_manager.prepare_run(make_args(wd, "-o", "other.hdf5", *REPLICA_OPTION))


# ------------------------------------------------------------ the smoke test
def test_smoke_runs_the_replicas(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "-a",
        "mfda-smoke",
        "--forward-model",
        "dummy",
        "--molecules",
        "32",
        "--workdir",
        str(tmp_path),
    ]
    args = parser().parse_args([*argv, "--replicas", "3"])
    assert run_manager.mfda_smoke(args) == 0
    out = capsys.readouterr().out
    entries = sorted(p.parent for p in (tmp_path / "smoke").glob("N32/*/result.json"))
    assert len(entries) == 3
    values = [json.loads((e / "result.json").read_text())["D"] for e in entries]
    assert f"D = {math.fsum(values) / 3:.6f} 1e-9 m^2/s" in out
    assert "mean of 3 replicas, 3 computed" in out
    assert (
        sorted(
            Path(line.split(": ", 1)[1])
            for line in out.splitlines()
            if line.startswith("Evaluation directory")
        )
        == entries
    )
    # a second call finds all replicas in the cache
    assert run_manager.mfda_smoke(args) == 0
    assert "mean of 3 replicas, 0 computed" in capsys.readouterr().out
    with pytest.raises(ValueError, match="--replicas needs one value per level"):
        run_manager.mfda_smoke(parser().parse_args([*argv, "--replicas", "3", "1"]))


def test_smoke_output_without_replicas_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = parser().parse_args(
        [
            "-a",
            "mfda-smoke",
            "--forward-model",
            "dummy",
            "--molecules",
            "32",
            "--workdir",
            str(tmp_path),
        ]
    )
    for source in ("computed", "cache"):
        run_manager.mfda_smoke(args)
        warning, *lines = capsys.readouterr().out.splitlines()
        assert warning.startswith("Warning: --forward-model is not 'md'")
        (entry,) = (tmp_path / "smoke").glob("N32/*")
        d = json.loads((entry / "result.json").read_text())["D"]
        assert lines[0].startswith("N = 32, theta = [")
        assert lines[1].startswith(f"D = {d:.6f} 1e-9 m^2/s ({source}, ")
        assert lines[2:] == [f"Evaluation directory: {entry}"]


# ------------------------------------------------------- the chain's values
def mean_dummy(n: int, theta: np.ndarray) -> float:
    """Mean of the dummy model over the replicas of ``REPLICAS``, by hand."""
    key = evaluation_key(n, theta)
    values = [
        DummyForwardModel()(n, theta, seeds=replica_seeds(key, r))
        for r in range(REPLICAS[n])
    ]
    return math.fsum(values) / len(values)


def test_chain_receives_the_mean_of_the_replicas(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    args = make_args(wd, *REPLICA_OPTION)
    markov_chain_eval(args)
    # the same chain with a forward model that averages by hand, no cache
    expected = run_chain(build_config(args), mean_dummy, np.random.default_rng([7, 0]))
    chain = read_chain(wd)
    for level in (1, 2, 3):
        np.testing.assert_array_equal(
            chain[f"samples_level{level}"], expected.samples[level - 1]
        )
    np.testing.assert_array_equal(chain["estimator"], expected.estimator)
    # the replicas change the chain: it differs from the run with one replica
    markov_chain_eval(make_args(tmp_path / "one"))
    assert not np.array_equal(
        chain["estimator"], read_chain(tmp_path / "one")["estimator"]
    )
    with h5py.File(wd / "chain_000.hdf5", "r") as f:
        assert f.attrs["replicas"].tolist() == [3, 1, 2]


def test_every_replica_is_a_cache_entry_and_is_counted(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    _, settings, _ = run_manager.prepare_run(make_args(wd, *REPLICA_OPTION))
    (result,), failed = run_manager.run_chains(wd, settings)
    assert not failed
    # M_k result files per parameter set on level k
    cache = wd / "cache" / "chain_000"
    for n, m in REPLICAS.items():
        thetas: dict[tuple[str, ...], int] = defaultdict(int)
        for path in cache.glob(f"N{n}/*/result.json"):
            thetas[tuple(json.loads(path.read_text())["theta_hex"].values())] += 1
        assert thetas and set(thetas.values()) == {m}
    # the counters count replicas: every result file was computed once
    assert result["n_computed"] == n_results(wd)
    assert result["n_hits"] > 0


# ------------------------------------------------------------------ restart
class Interrupted:
    """Dummy forward model that fails after ``limit`` new evaluations in total.

    The limit is shared by all instances (one per lane of replicas).
    """

    count = 0
    lock = threading.Lock()

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.inner = DummyForwardModel()

    def __call__(
        self, n: int, theta: np.ndarray, seeds: tuple[int, int] | None = None
    ) -> float:
        with Interrupted.lock:
            Interrupted.count += 1
            if Interrupted.count > self.limit:
                raise RuntimeError("interrupted")
        return self.inner(n, theta, seeds=seeds)


def test_restart_reuses_finished_replicas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = tmp_path / "ref"
    markov_chain_eval(make_args(ref, *REPLICA_OPTION))

    # Stop in the first evaluation on level 1 (three replicas): two of its
    # replicas finish, the third one fails.
    wd = tmp_path / "interrupted"
    original = run_manager.make_inner_model
    monkeypatch.setattr(Interrupted, "count", 0)
    limit = n_before_level_one(make_args(ref, *REPLICA_OPTION)) + 2
    monkeypatch.setattr(
        run_manager, "make_inner_model", lambda s, c: Interrupted(limit)
    )
    with pytest.raises(RuntimeError, match="failed"):
        markov_chain_eval(make_args(wd, *REPLICA_OPTION))
    assert not (wd / "chain_000.hdf5").exists()
    # an evaluation of level 1 is incomplete: two of its three replicas exist
    assert n_results(wd, 64) == 2
    assert n_results(wd) == limit

    # restart: same command, working model; only the missing ones are computed
    monkeypatch.setattr(run_manager, "make_inner_model", original)
    _, settings, restart = run_manager.prepare_run(make_args(wd, *REPLICA_OPTION))
    assert restart
    (result,), failed = run_manager.run_chains(wd, settings)
    assert not failed
    assert result["n_computed"] == n_results(ref) - limit
    assert n_results(wd) == n_results(ref)
    a, b = read_chain(ref), read_chain(wd)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def n_before_level_one(args: argparse.Namespace) -> int:
    """Count the replica evaluations of a chain before its first one on level 1.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments of a run with the dummy model and ``REPLICAS``.

    Returns
    -------
    int
        Number of cache entries that chain 0 writes on levels 2 and 3 before
        it evaluates level 1 (``N = 64``) for the first time.
    """
    order: list[tuple[int, bytes]] = []

    def recorder(n: int, theta: np.ndarray) -> float:
        order.append((n, theta.tobytes()))
        return mean_dummy(n, theta)

    run_chain(build_config(args), recorder, np.random.default_rng([7, 0]))
    first = next(i for i, (n, _) in enumerate(order) if n == 64)
    return sum(REPLICAS[n] for n, _ in set(order[:first]))


# ------------------------------------------- concurrency in a chain worker
MD_ARGV = [
    "-a",
    "markov-chain",
    "--forward-model",
    "md",
    "--lammps-cmd",
    fake_md_tool.LAMMPS_CMD,
    "--chains",
    "2",
    "--molecules",
    "64",
    "32",
    "--replicas",
    "2",
    "3",
    "--mcchainlength",
    "2",
    "--mcsubchainlength",
    "1",
    "--mcburnin",
    "0",
    "--likelihood-widths",
    "0.5",
    "0.5",
    "--fs-correction",
    "none",
    "--seed",
    "3",
]


def test_replicas_run_concurrently_inside_chain_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real processes: two chain workers, each starting its replicas at once.

    The fake LAMMPS of every replica blocks until all replicas of its
    evaluation are running (see ``fake_md_tool``), so the run only finishes if
    the replicas of one evaluation run at the same time.
    """
    log_dir = tmp_path / "log"
    env = fake_md_tool.install(tmp_path / "bin", log_dir, {64: 2, 32: 3}, timeout=30)
    for name, value in env.items():
        monkeypatch.setenv(name, value)  # inherited by the chain workers
    wd = tmp_path / "run"
    assert markov_chain_eval(parser().parse_args([*MD_ARGV, "--workdir", str(wd)])) == 0

    records = fake_md_tool.read_records(log_dir)
    by_evaluation: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_evaluation[rec["evaluation"]].append(rec)
    levels = {rec["n"] for rec in records}
    assert levels == {64, 32}  # both levels were evaluated (seed chosen so)
    for group in by_evaluation.values():
        n = group[0]["n"]
        # M_k replicas per evaluation, each a process of its own with own seed
        assert len(group) == {64: 2, 32: 3}[n]
        assert len({rec["pid"] for rec in group}) == len(group)
        assert len({rec["seed"] for rec in group}) == len(group)
        assert len({rec["entry"] for rec in group}) == len(group)
        # they overlapped in time
        assert max(rec["start"] for rec in group) < min(rec["end"] for rec in group)
        assert {rec["ncpu"] for rec in group} == {2 if n == 64 else 1}

    # the LAMMPS processes are children of the two chain workers, not of pytest
    parents: dict[str, set[int]] = defaultdict(set)
    for rec in records:
        parents[rec["chain"]].add(rec["ppid"])
    assert sorted(parents) == ["chain_000", "chain_001"]
    assert all(len(p) == 1 for p in parents.values())
    assert parents["chain_000"] != parents["chain_001"]
    assert os.getpid() not in parents["chain_000"] | parents["chain_001"]

    # per-call state did not mix: every result file holds the D, the cost and
    # the attempt directory of its own replica
    files = list((wd / "cache").glob("chain_*/N*/*/result.json"))
    assert len(files) == len(records)
    for path in files:
        result = json.loads(path.read_text())
        seed = result["seeds"]["velocity"]
        assert result["D"] == pytest.approx(fake_md_tool.fake_d(seed), rel=1e-12)
        assert result["cpu_time_s"] == (
            fake_md_tool.fake_wall_seconds(seed) * result["n_mpi"]
        )
        assert Path(result["attempt_dir"]).parent == path.parent


@pytest.fixture
def forkserver_started_before_the_test() -> Iterator[None]:
    """Make ``forkserver`` the default start method, with its server running.

    The server is started before the test changes the environment, as an
    earlier test with several chains does on Linux with Python 3.14, where
    ``forkserver`` is the default. Workers forked by this server keep the
    environment the server started with. The previous default is restored.
    """
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("the forkserver start method is not available")
    before = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method("forkserver", force=True)
    multiprocessing.forkserver.ensure_running()
    yield
    multiprocessing.set_start_method(before, force=True)


@pytest.mark.usefixtures("forkserver_started_before_the_test")
def test_chain_workers_see_the_environment_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chain workers find the programs on the ``PATH`` set before the run.

    With the platform default start method, the workers of this run would be
    forked from the server started by the fixture, without the fake programs
    on their ``PATH``.
    """
    env = fake_md_tool.install(
        tmp_path / "bin", tmp_path / "log", {64: 2, 32: 3}, timeout=30
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    wd = tmp_path / "run"
    assert markov_chain_eval(parser().parse_args([*MD_ARGV, "--workdir", str(wd)])) == 0
    records = fake_md_tool.read_records(tmp_path / "log")
    assert {rec["chain"] for rec in records} == {"chain_000", "chain_001"}
