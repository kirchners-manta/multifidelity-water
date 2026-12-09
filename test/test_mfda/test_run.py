"""End-to-end tests of the MFDA run management with the dummy forward model."""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from mfwater.algo_mfda import run_manager
from mfwater.algo_mfda.arguments import build_config
from mfwater.algo_mfda.run_manager import markov_chain_eval, mfda_smoke
from mfwater.argparser import parser
from mfwater.md.dummy import DummyForwardModel

BASE = [
    "-a",
    "markov-chain",
    "--forward-model",
    "dummy",
    "--models",
    "3",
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


def make_args(workdir: Path, *extra: str) -> argparse.Namespace:
    """Parse arguments for a run in ``workdir`` (later options override earlier)."""
    return parser().parse_args([*BASE, "--workdir", str(workdir), *extra])


def read_chain(workdir: Path, c: int = 0) -> dict[str, np.ndarray]:
    """Read all datasets of a chain file."""
    with h5py.File(workdir / f"chain_{c:03d}.hdf5", "r") as f:
        return {k: np.asarray(f[k]) for k in f}


def test_complete_run(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    assert markov_chain_eval(make_args(wd)) == 0
    assert (wd / "manifest.json").exists()
    assert (wd / "chain_000.hdf5").exists()
    assert (wd / "default.hdf5").exists()
    assert list((wd / "cache" / "chain_000").glob("N*/*/result.json"))
    chain = read_chain(wd)
    # B = 2 is run in addition: K_1 = M_1 = 8
    assert chain["samples_level1"].shape == (8, 3)
    assert chain["samples_level3"].shape == (8 * 2 * 3, 3)
    with h5py.File(wd / "chain_000.hdf5", "r") as f:
        assert f.attrs["chain_length"] == 8
        assert f.attrs["n_burnin"] == 2
        assert f.attrs["n_steps_total"] == 10


def test_burnin_zero_warns_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    markov_chain_eval(make_args(tmp_path / "run", "--mcburnin", "0", "--chains", "2"))
    assert capsys.readouterr().out.count("--mcburnin 0") == 1


def test_print_level_not_compared(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    args = make_args(wd, "-o", "other.hdf5")
    args.print_level = 1
    _, settings, restart = run_manager.prepare_run(args)
    assert restart and settings["print_level"] == 1


class Interrupted:
    """Dummy forward model that fails after ``limit`` new evaluations."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.count = 0
        self.inner = DummyForwardModel()

    def __call__(self, n_molecules: int, theta: np.ndarray) -> float:
        if self.count >= self.limit:
            raise RuntimeError("interrupted")
        self.count += 1
        return self.inner(n_molecules, theta)


def test_restart_reproduces_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = tmp_path / "ref"
    markov_chain_eval(make_args(ref))

    wd = tmp_path / "interrupted"
    original = run_manager.make_inner_model
    monkeypatch.setattr(
        run_manager, "make_inner_model", lambda s, c: Interrupted(limit=5)
    )
    with pytest.raises(RuntimeError, match="failed"):
        markov_chain_eval(make_args(wd))
    assert not (wd / "chain_000.hdf5").exists()
    assert not (wd / "default.hdf5").exists()
    cached = list((wd / "cache" / "chain_000").glob("N*/*/result.json"))
    assert len(cached) == 5

    # restart: same command, working model; cached evaluations are reused
    monkeypatch.setattr(run_manager, "make_inner_model", original)
    markov_chain_eval(make_args(wd))
    a, b = read_chain(ref), read_chain(wd)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_restart_skips_finished_chains_and_refuses_complete_run(
    tmp_path: Path,
) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    before = (wd / "chain_000.hdf5").stat().st_mtime_ns
    with pytest.raises(FileExistsError, match="complete"):
        markov_chain_eval(make_args(wd))
    assert (wd / "chain_000.hdf5").stat().st_mtime_ns == before
    # new summary name, chain file exists: chain is skipped, not overwritten
    markov_chain_eval(make_args(wd, "-o", "second.hdf5"))
    assert (wd / "chain_000.hdf5").stat().st_mtime_ns == before
    assert (wd / "second.hdf5").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--seed", "8"],
        ["--mcburnin", "3"],
        ["--params", "lj"],
        ["--chains", "2"],
        ["--likelihood-widths", "0.01", "0.02", "0.04"],
        ["--fs-correction", "none"],
        ["--replicas", "2", "1", "1"],
    ],
)
def test_manifest_mismatch(tmp_path: Path, extra: list[str]) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    manifest = (wd / "manifest.json").read_text()
    with pytest.raises(ValueError, match="differ from the manifest"):
        markov_chain_eval(make_args(wd, "-o", "other.hdf5", *extra))
    assert (wd / "manifest.json").read_text() == manifest


_DELETE = object()


def _edit_manifest(wd: Path, **changes: object) -> None:
    """Modify entries of the manifest of ``wd`` (``_DELETE`` removes a key)."""
    path = wd / "manifest.json"
    data = json.loads(path.read_text())
    for k, v in changes.items():
        if v is _DELETE:
            data.pop(k, None)
        else:
            data[k] = v
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "key, value", [("git_hash", "0" * 40), ("version", "0.0.0-old")]
)
def test_manifest_warn_keys_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], key: str, value: str
) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    _edit_manifest(wd, **{key: value})
    capsys.readouterr()
    _, _, restart = run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))
    assert restart
    assert f"Warning: {key} differs" in capsys.readouterr().out


def test_dirty_tree_warns(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    monkeypatch.setattr(run_manager, "git_dirty", lambda: True)
    capsys.readouterr()
    run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))
    assert "Warning: the package source has uncommitted changes" in (
        capsys.readouterr().out
    )


def test_manifest_without_git_info_is_accepted(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    _edit_manifest(wd, git_hash=None, git_dirty=None)
    run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))


def test_lammps_cmd_not_compared(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    _edit_manifest(wd, lammps_cmd="srun -n {ncpu} lmp -i {input}")
    _, _, restart = run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))
    assert restart


def test_manifest_stores_algorithm_version_and_git_dirty(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    data = json.loads((wd / "manifest.json").read_text())
    assert data["algorithm_version"] == run_manager.ALGORITHM_VERSION == 5
    assert "git_dirty" in data


@pytest.mark.parametrize("old", [_DELETE, 1, 2, 3, 4])
def test_old_algorithm_version_refused(tmp_path: Path, old: object) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd))
    _edit_manifest(wd, algorithm_version=old)
    with pytest.raises(ValueError, match="algorithm changed"):
        run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))


def test_restart_without_seed_uses_manifest_seed(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    argv = [a for a in BASE if a not in ("--seed", "7")]
    args = parser().parse_args([*argv, "--workdir", str(wd)])
    assert args.seed is None
    run_manager.prepare_run(args)
    seed = json.loads((wd / "manifest.json").read_text())["seed"]
    _, settings, restart = run_manager.prepare_run(args)
    assert restart and settings["seed"] == seed


def test_chain_file_ignores_leftover_of_same_process_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leftover temporary file of a dead process with our id does not block us."""
    monkeypatch.setattr(os, "getpid", lambda: 4242)
    wd = tmp_path / "run"
    wd.mkdir()
    leftover = wd / ".chain_000.4242.tmp.hdf5"
    leftover.write_text("garbage")
    assert markov_chain_eval(make_args(wd)) == 0
    assert (wd / "chain_000.hdf5").exists()
    assert leftover.read_text() == "garbage"
    assert [p.name for p in wd.glob(".chain_*")] == [leftover.name]


def test_write_manifest_ignores_leftover_of_same_process_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leftover temporary file of a dead process with our id does not block us."""
    monkeypatch.setattr(os, "getpid", lambda: 4242)
    leftover = tmp_path / ".manifest.json.4242.tmp"
    leftover.write_text("garbage")
    path = tmp_path / "manifest.json"
    run_manager.write_manifest(path, {"seed": 1})
    assert json.loads(path.read_text()) == {"seed": 1}
    with pytest.raises(FileExistsError):
        run_manager.write_manifest(path, {"seed": 2})
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".manifest.json.4242.tmp",
        "manifest.json",
    ]


def test_two_chains(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    markov_chain_eval(make_args(wd, "--chains", "2"))
    c0, c1 = read_chain(wd, 0), read_chain(wd, 1)
    assert not np.array_equal(c0["samples_level1"], c1["samples_level1"])
    assert (wd / "cache" / "chain_000").is_dir()
    assert (wd / "cache" / "chain_001").is_dir()
    with h5py.File(wd / "default.hdf5", "r") as f:
        np.testing.assert_allclose(
            f["estimator"], (c0["estimator"] + c1["estimator"]) / 2
        )
        np.testing.assert_allclose(
            f["estimator_std_between_chains"],
            np.std([c0["estimator"], c1["estimator"]], axis=0, ddof=1),
        )


def test_single_subchain_value_is_broadcast() -> None:
    likelihood = ["--likelihood-widths", "0", "0", "0", "--fs-correction", "none"]
    args = parser().parse_args(
        ["--models", "3", "--molecules", "64", "32", "16", "--mcsubchainlength", "4"]
        + likelihood
    )
    assert build_config(args).subchain_lengths == (4, 4)
    args = parser().parse_args(["--molecules", "64", "32", "16"] + likelihood)
    assert build_config(args).subchain_lengths == (10, 10)
    assert args.n_mc_chain_length == 1000 and args.n_mc_burnin == 100


def test_ncpu(capsys: pytest.CaptureFixture[str]) -> None:
    args = parser().parse_args(
        ["-a", "mfda-ncpu", "--molecules", "1000", "500", "--chains", "3"]
    )
    assert run_manager.mfda_ncpu(args) == 0
    assert capsys.readouterr().out.strip() == "24"  # 3 * calc_cpus(1000) = 3 * 8


@pytest.mark.parametrize(
    "replicas, chains, expected",
    [
        # calc_cpus is 8, 2, 1 for N = 1024, 128, 32
        (["4", "1", "1"], "2", 64),  # 2 x max(4 x 8, 1 x 2, 1 x 1)
        (["1", "8", "1"], "1", 16),  # the peak can be on a coarse level
        (["1", "1", "1"], "3", 24),  # as without the option
    ],
)
def test_ncpu_counts_the_replicas(
    capsys: pytest.CaptureFixture[str], replicas: list[str], chains: str, expected: int
) -> None:
    argv = ["-a", "mfda-ncpu", "--molecules", "1024", "128", "32", "--chains", chains]
    args = parser().parse_args([*argv, "--replicas", *replicas])
    assert run_manager.required_cpus(args) == expected
    assert run_manager.mfda_ncpu(args) == 0
    assert capsys.readouterr().out.strip() == str(expected)
    assert run_manager.cpus_per_level(args) == [
        (1024, int(replicas[0]), 8),
        (128, int(replicas[1]), 2),
        (32, int(replicas[2]), 1),
    ]
    with pytest.raises(ValueError, match="--replicas needs one value per level"):
        run_manager.required_cpus(parser().parse_args([*argv, "--replicas", "4"]))


def test_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
    assert mfda_smoke(args) == 0
    assert "D = " in capsys.readouterr().out
    assert list((tmp_path / "smoke").glob("N32/*/result.json"))
    args.n_molecules = [32, 16]
    with pytest.raises(ValueError, match="exactly one"):
        mfda_smoke(args)


def test_config_is_archived(tmp_path: Path) -> None:
    """The TOML file is copied once; changed content gets a new name."""
    wd = tmp_path / "run"
    cfg = tmp_path / "my.toml"
    cfg.write_text("seed = 7\n")
    run_manager.prepare_run(make_args(wd, "-c", str(cfg)))
    assert (wd / "config.toml").read_text() == "seed = 7\n"
    # identical restart: no second copy
    run_manager.prepare_run(make_args(wd, "-c", str(cfg)))
    assert not (wd / "config_1.toml").exists()
    # edited file (same scientific settings): kept next to the first one
    cfg.write_text("seed = 7\n# edited\n")
    run_manager.prepare_run(make_args(wd, "-c", str(cfg)))
    assert (wd / "config.toml").read_text() == "seed = 7\n"
    assert (wd / "config_1.toml").read_text() == "seed = 7\n# edited\n"


def _archive_concurrently(wd: Path, configs: list[Path]) -> None:
    """Call ``archive_config`` from one thread per file, all released together."""
    barrier = threading.Barrier(len(configs))

    def job(cfg: Path) -> None:
        barrier.wait()
        run_manager.archive_config(wd, cfg)

    with ThreadPoolExecutor(len(configs)) as pool:
        for future in [pool.submit(job, cfg) for cfg in configs]:
            future.result()


def test_archive_config_concurrent_same_content(tmp_path: Path) -> None:
    """Jobs with identical configs leave exactly one copy and no temporary file."""
    # a large file makes a partial write visible to a reader on the old code
    content = "seed = 7\n" + "# padding\n" * 200_000
    for repeat in range(30):
        wd = tmp_path / f"same_{repeat}"
        wd.mkdir()
        cfg = tmp_path / f"same_{repeat}.toml"
        cfg.write_text(content)
        _archive_concurrently(wd, [cfg] * 8)
        assert sorted(p.name for p in wd.iterdir()) == ["config.toml"]
        assert (wd / "config.toml").read_text() == content


def test_archive_config_concurrent_different_content(tmp_path: Path) -> None:
    """Two kinds of configs end as config.toml and config_1.toml, one each."""
    contents = ["seed = 1\n" + "# a\n" * 200_000, "seed = 2\n" + "# b\n" * 200_000]
    cfgs = []
    for i, text in enumerate(contents):
        cfg = tmp_path / f"cfg_{i}.toml"
        cfg.write_text(text)
        cfgs.append(cfg)
    for repeat in range(30):
        wd = tmp_path / f"diff_{repeat}"
        wd.mkdir()
        _archive_concurrently(wd, cfgs * 4)
        assert sorted(p.name for p in wd.iterdir()) == ["config.toml", "config_1.toml"]
        stored = {(wd / n).read_text() for n in ("config.toml", "config_1.toml")}
        assert stored == set(contents)


def test_archive_config_removes_temporary_file_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing link leaves no temporary file behind."""
    cfg = tmp_path / "my.toml"
    cfg.write_text("seed = 7\n")
    wd = tmp_path / "run"
    wd.mkdir()

    def broken_link(src: Path, dst: Path) -> None:
        raise OSError("link failed")

    monkeypatch.setattr(os, "link", broken_link)
    with pytest.raises(OSError, match="link failed"):
        run_manager.archive_config(wd, cfg)
    assert not list(wd.iterdir())


def test_no_config_no_archive(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    run_manager.prepare_run(make_args(wd))
    assert not list(wd.glob("config*.toml"))


def test_manifest_stores_likelihood_settings(tmp_path: Path) -> None:
    from mfwater.algo_mfda.finite_size import yeh_hummer_correction

    wd = tmp_path / "run"
    _, settings, _ = run_manager.prepare_run(make_args(wd))
    stored = json.loads((wd / "manifest.json").read_text())
    assert stored["algorithm_version"] == 5
    assert stored["likelihood_widths"] == [0.01, 0.02, 0.03]
    assert stored["fs_correction"] == "yeh-hummer"
    assert stored["fs_corrections"] == [
        yeh_hummer_correction(n, False) for n in (64, 32, 16)
    ]
    # round trip: the config rebuilt from the manifest carries the stored values
    cfg = run_manager.config_from_settings(stored)
    assert cfg.likelihood_widths == (0.01, 0.02, 0.03)
    assert cfg.fs_corrections == tuple(stored["fs_corrections"])
    assert (
        cfg.fs_corrections == run_manager.config_from_settings(settings).fs_corrections
    )


def test_restart_refused_if_resolved_correction_differs(tmp_path: Path) -> None:
    # same option names, but different C_k stored (e.g. changed constants)
    wd = tmp_path / "run"
    run_manager.prepare_run(make_args(wd))
    _edit_manifest(wd, fs_corrections=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="fs_corrections"):
        run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))


def test_restart_accepts_rounding_of_resolved_correction_and_uses_stored(
    tmp_path: Path,
) -> None:
    """A difference in the last bit is no reason to refuse; the stored values win."""
    wd = tmp_path / "run"
    _, first, _ = run_manager.prepare_run(make_args(wd))
    shifted = [c * (1 + 1e-12) for c in first["fs_corrections"]]
    _edit_manifest(wd, fs_corrections=shifted)
    _, settings, restart = run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))
    assert restart
    assert settings["fs_corrections"] == shifted
    assert run_manager.config_from_settings(settings).fs_corrections == tuple(shifted)


def test_restart_refuses_correction_list_of_other_length(tmp_path: Path) -> None:
    wd = tmp_path / "run"
    _, first, _ = run_manager.prepare_run(make_args(wd))
    _edit_manifest(wd, fs_corrections=first["fs_corrections"][:2])
    with pytest.raises(ValueError, match="fs_corrections"):
        run_manager.prepare_run(make_args(wd, "-o", "other.hdf5"))


def test_missing_likelihood_options_are_errors(tmp_path: Path) -> None:
    base = ["--molecules", "64", "32"]
    with pytest.raises(ValueError, match="--likelihood-widths is required"):
        build_config(parser().parse_args(base + ["--fs-correction", "none"]))
    with pytest.raises(ValueError, match="--fs-correction is required"):
        build_config(parser().parse_args(base + ["--likelihood-widths", "0", "0"]))
    with pytest.raises(
        ValueError, match="--likelihood-widths needs one value per level"
    ):
        build_config(
            parser().parse_args(
                base + ["--likelihood-widths", "0", "--fs-correction", "none"]
            )
        )


def test_toml_options(tmp_path: Path) -> None:
    from mfwater.argparser import parse_args

    cfg = tmp_path / "run.toml"
    cfg.write_text(
        'forward-model = "dummy"\nmolecules = [64, 32]\nlikelihood-widths = [0.0, 0.05]\nfs-correction = "none"\n'
    )
    args = parse_args(parser(), ["-a", "markov-chain", "-c", str(cfg)])
    config = build_config(args)
    assert config.likelihood_widths == (0.0, 0.05)
    assert config.fs_corrections == (0.0, 0.0)


def test_write_manifest_leaves_no_temporary_file_on_error(tmp_path: Path) -> None:
    """A manifest that cannot be serialized leaves neither a target nor a temporary file."""
    with pytest.raises(TypeError):
        run_manager.write_manifest(tmp_path / "manifest.json", {"a": {1, 2}})
    assert list(tmp_path.iterdir()) == []


def test_chain_file_leaves_no_temporary_file_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing ``write_results`` leaves no temporary chain file; the error propagates."""

    def failing_write_results(path: Path, *args: object, **kwargs: object) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("simulated write error")

    monkeypatch.setattr(run_manager, "write_results", failing_write_results)
    wd = tmp_path / "run"
    wd.mkdir()
    settings = run_manager.build_settings(make_args(wd), 1)
    with pytest.raises(OSError, match="simulated write error"):
        run_manager._run_one_chain(0, settings, str(wd))
    assert not any(
        p.name.endswith(".tmp.hdf5") or ".tmp" in p.name for p in wd.iterdir()
    )


def test_simultaneous_first_start_continues_as_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slower of two fresh jobs reads the manifest of the faster one."""
    wd = tmp_path / "run"
    faster = run_manager.build_settings(make_args(wd, "--seed", "123"), 123)
    write_manifest = run_manager.write_manifest

    def write_after_faster_job(path: Path, settings: dict[str, Any]) -> None:
        # the faster job writes its manifest between our exists-check and our write
        write_manifest(path, faster)
        write_manifest(path, settings)

    monkeypatch.setattr(run_manager, "write_manifest", write_after_faster_job)
    args = parser().parse_args(
        [*(a for a in BASE if a not in ("--seed", "7")), "--workdir", str(wd)]
    )
    _, settings, restart = run_manager.prepare_run(args)
    assert restart
    assert settings["seed"] == 123
    assert settings["fs_corrections"] == faster["fs_corrections"]  # the stored ones
    assert json.loads((wd / "manifest.json").read_text())["seed"] == 123
