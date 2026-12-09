"""Run management for MFDA chains: manifest, parallel chains, restart, smoke test.

Technical side. This module organizes a ``markov-chain`` run around the
sampler and contains no part of the algorithm. The sampler is called in one
place, :func:`_run_one_chain`, as ``run_chain(config, forward, rng, seed)``
(:func:`.engine.run_chain`).

What :func:`markov_chain_eval` does, in order:

1. :func:`prepare_run` checks the arguments and refuses a run whose summary
   file exists. Then it creates the run directory and writes the manifest, or
   compares the arguments with the manifest of an existing run directory
   (restart). In both cases it keeps a copy of the configuration file given
   with ``-c`` in the run directory.
2. :func:`run_chains` runs the unfinished chains at the same time, each in its
   own process. The processes are started with the ``spawn`` method on every
   platform: each one is a new Python interpreter that receives the
   environment of the calling process at that moment (``PATH``, the SLURM
   variables) and gets everything else through the arguments of
   :func:`_run_one_chain`. If only one chain is left to run, it runs in the
   calling process. For each chain, :func:`_run_one_chain` builds the configuration,
   the forward model with its cache and the random number generator
   ``default_rng([seed, chain])``, runs the sampler and writes
   ``chain_{c:03d}.hdf5``.
3. The summary file is written from the estimators of all chains: their mean,
   which is the estimator of the run, and their standard deviation.

Run directory layout (``--workdir``)::

    manifest.json                 arguments, seed, algorithm and package version, git hash
    cache/chain_{c:03d}/          evaluation cache of chain c (and MD output)
        N{n}/{key_hash}/result.json
        N{n}/{key_hash}/attempt_{k}/{siminp,simout,msd}/
                                  with ``replicas`` > 1 on a level: one such
                                  directory per replica of a parameter set
    chain_{c:03d}.hdf5            result of chain c
    <-o file>                     combined summary (default ``default.hdf5``)

Restart works by deterministic replay: a chain is rerun from the beginning with
the same seed, and every evaluation already in the cache returns instantly. The
manifest guards against replaying with different settings. Nothing in the run
directory is ever overwritten or deleted.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import secrets
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ..__version__ import __version__
from ..md.dummy import DummyForwardModel
from ..md.forward_model import ForwardModel
from ..md.pipeline import MDForwardModel
from ..md.replicas import ReplicatedForwardModel
from ..md.system import calc_cpus
from .arguments import (
    as_int_list,
    build_config,
    make_config,
    resolve_likelihood_settings,
    resolve_replicas,
    resolve_subchain_lengths,
)
from .engine import MFDAConfig, run_chain
from .problem import PRIOR_MEANS
from .result_files import load_finished_chain, write_results, write_summary

MANIFEST_NAME = "manifest.json"

#: Version of the algorithm as far as results are concerned. Bump it whenever a
#: change alters the results of a replay with identical settings (a restart
#: would then silently mix old cached evaluations with new chain logic).
#: 1 = initial scheme, 2 = burn-in added to the chain length,
#: 3 = MD protocol (250 ps equilibration + 1 ns production, longer minimizer cap),
#: 4 = per-level likelihood with likelihood width t_l and finite-size correction C_l,
#: 5 = experimental variance of the likelihood is the squared standard deviation of
#: the reference values instead of the squared standard error. The bump also covers
#: the per-level ``replicas`` option merged just before: a run directory started
#: with replicas must not be continued by code that predates it.
#: Not bumped for the platform-independent Gaussian draws (``mfwater.random_draws``):
#: replays on Linux x86_64 with the standard NumPy builds are unchanged, whereas
#: run directories started on macOS arm64 before that change diverge when they are
#: continued (see the docstring of ``test/test_mfda/test_replica_regression.py``).
ALGORITHM_VERSION = 5

#: Manifest entries that must be identical for a restart (error otherwise).
_STRICT_KEYS = (
    "algorithm_version",
    "forward_model",
    "orthoboxy",
    "molecules",
    "n_models",
    "subchain_lengths",
    "chain_length",
    "burnin",
    "likelihood_widths",
    "fs_correction",
    "fs_corrections",
    "replicas",
    "params",
    "n_chains",
    "seed",
)


def make_inner_model(settings: dict[str, Any], cache_dir: Path) -> ForwardModel:
    """Create the (uncached) forward model selected by ``--forward-model``.

    Parameters
    ----------
    settings : dict
        Manifest settings (see :func:`build_settings`).
    cache_dir : Path
        Cache directory of the chain; MD attempts are written below it.

    Returns
    -------
    ForwardModel
        The forward model.
    """
    if settings["forward_model"] == "dummy":
        return DummyForwardModel()
    return MDForwardModel(
        cache_dir,
        orthoboxy=settings["orthoboxy"],
        lammps_cmd=settings["lammps_cmd"],
    )


def git_hash() -> str | None:
    """Return the git hash of the package source, or ``None`` if unavailable.

    The hash is stored in the manifest of a run, so that the code version that
    produced a result can be found again. On a restart a different hash only
    prints a warning. The manifests of ``markov-chain`` and of ``mfmc-run``
    both use this function.

    Returns
    -------
    str or None
        Output of ``git rev-parse HEAD`` in the directory of this module, that
        is, the commit of the checkout the package is imported from. ``None``
        if git is not installed or the package is not in a git checkout (for
        example after ``pip install``).
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        # no git or not a checkout (e.g. pip install): nothing to compare
        return None
    return out.stdout.strip() or None


def git_dirty() -> bool | None:
    """Return whether the package source has uncommitted changes.

    With uncommitted changes the git hash does not identify the code that ran.
    The flag is therefore stored in the manifest next to the hash (see
    :func:`git_hash`), and a restart prints a warning if it is set. The
    manifests of ``markov-chain`` and of ``mfmc-run`` both use this function.

    Returns
    -------
    bool or None
        ``True`` if ``git status --porcelain`` in the directory of this module
        prints anything, ``False`` if it prints nothing, and ``None`` if git
        is not installed or the package is not in a git checkout.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.stdout.strip())


def build_settings(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Collect all settings of a run.

    ``lammps_cmd`` and ``print_level`` are stored but not compared on a restart
    (see :func:`check_manifest`). The number of levels is
    ``len(--molecules)``; ``--models`` is ignored.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.
    seed : int
        Resolved seed entropy.

    Returns
    -------
    dict
        JSON-serializable settings, the content of the manifest.

    Raises
    ------
    ValueError
        If ``--likelihood-widths`` or ``--fs-correction`` is missing, the
        number of likelihood widths or of replicas differs from the number of
        levels. A missing
        ``--replicas`` is no error: it stands for one replica on every level.
    """
    molecules = as_int_list(args.n_molecules)
    # resolved C_l are stored too: replay depends on the numbers, not only on the name
    likelihood_widths, fs_corrections = resolve_likelihood_settings(args)
    return {
        "algorithm_version": ALGORITHM_VERSION,
        "forward_model": args.forward_model,
        "orthoboxy": bool(args.orthoboxy),
        "lammps_cmd": args.lammps_cmd,
        "molecules": molecules,
        "n_models": len(molecules),
        "subchain_lengths": resolve_subchain_lengths(
            args.n_mc_subchain_lengths, len(molecules)
        ),
        "chain_length": int(args.n_mc_chain_length),
        "burnin": int(args.n_mc_burnin),
        "likelihood_widths": likelihood_widths,
        "fs_correction": args.fs_correction,
        "fs_corrections": fs_corrections,
        "replicas": resolve_replicas(args),
        "params": args.params,
        "n_chains": int(args.n_chains),
        "seed": int(seed),
        "version": __version__,
        "git_hash": git_hash(),
        "git_dirty": git_dirty(),
        "print_level": int(args.print_level),
    }


def config_from_settings(settings: dict[str, Any]) -> MFDAConfig:
    """Build the algorithm settings from the manifest settings.

    Every chain uses this function, so the sampler runs with the settings
    that were compared with the manifest. On a restart these are the settings
    of the current command line; ``print_level``, which is not compared, may
    differ from the manifest.

    Parameters
    ----------
    settings : dict
        Manifest settings (see :func:`build_settings`).

    Returns
    -------
    MFDAConfig
        Algorithm settings.

    Raises
    ------
    ValueError
        If :class:`~.engine.MFDAConfig` rejects the settings.
    """
    return make_config(
        settings["molecules"],
        settings["subchain_lengths"],
        settings["params"],
        settings["chain_length"],
        settings["burnin"],
        likelihood_widths=settings["likelihood_widths"],
        fs_corrections=settings["fs_corrections"],
        replicas=settings["replicas"],
        print_level=settings["print_level"],
    )


def write_manifest(path: Path, settings: dict[str, Any]) -> None:
    """Write the manifest; an existing manifest is never overwritten.

    Parameters
    ----------
    path : Path
        Manifest file.
    settings : dict
        Settings to store.

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    """
    # Hard link of a temporary file: atomic, and fails if the target exists.
    # random name: a leftover or a process with the same id elsewhere cannot collide
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        # only our own temporary file is removed; it does not exist if open failed
        tmp.unlink(missing_ok=True)


def check_manifest(stored: dict[str, Any], settings: dict[str, Any]) -> None:
    """Compare the stored manifest with the current settings.

    Entries in ``_STRICT_KEYS`` must be identical, except ``fs_corrections``, which
    is a list of floats computed from constants at every start: its entries must
    agree within a relative tolerance of ``1e-9`` (the last bit may differ between
    machines or numpy versions). A restart then uses the stored values, see
    :func:`prepare_run`. A manifest without
    ``algorithm_version`` counts as version 1; a manifest without ``replicas``
    (written before the option existed) counts as one replica on every level,
    which is what such a run computed. A different git hash or package version
    only prints a warning prefixed with ``Warning:``, and so do uncommitted
    changes of the package source at the time of the restart, whatever the
    manifest says. ``lammps_cmd`` (it may change between restarts, for example
    ``mpirun`` to ``srun``) and ``print_level`` (it does not affect results) are
    stored for the record and not compared.

    Parameters
    ----------
    stored : dict
        Content of the existing manifest.
    settings : dict
        Settings of the current invocation.

    Raises
    ------
    ValueError
        If any strict entry differs.
    """
    # manifests written before a key existed: version 1, one replica per level
    stored = {
        "algorithm_version": 1,
        "replicas": [1] * len(stored.get("molecules", [])),
        **stored,
    }
    diffs = []
    for key in _STRICT_KEYS:
        old, new = stored.get(key), settings.get(key)
        same = old == new
        if (
            not same
            and key == "fs_corrections"
            and old
            and new
            and len(old) == len(new)
        ):
            same = bool(np.allclose(old, new, rtol=1e-9, atol=0.0))
        if not same:
            diffs.append(f"  {key}: manifest has {old!r}, now {new!r}")
    if diffs:
        hint = ""
        if stored["algorithm_version"] != settings["algorithm_version"]:
            hint = (
                " The algorithm changed since this run was started; its cached "
                "evaluations cannot be replayed with the current code."
            )
        raise ValueError(
            "Settings differ from the manifest of this run directory, refusing to "
            "restart (use a new --workdir for different settings)."
            + hint
            + "\n"
            + "\n".join(diffs)
        )

    # warn-only entries: a None (no git checkout) on either side cannot be compared
    for key in ("git_hash", "version"):
        old, new = stored.get(key), settings.get(key)
        if old is not None and new is not None and old != new:
            print(
                f"Warning: {key} differs from the manifest (manifest has {old!r}, "
                f"now {new!r}); the restart is only valid if the change does "
                "not affect the algorithm."
            )
    if settings.get("git_dirty"):
        print(
            "Warning: the package source has uncommitted changes; the restart "
            "may not replay the original run."
        )


def archive_config(workdir: Path, config: str | Path | None) -> None:
    """Keep a copy of the TOML configuration file in the run directory.

    The configuration file is the record of what was submitted. The copy
    survives edits of the original (e.g. between restarts). Nothing is ever
    overwritten: a file with new content is stored under the next free name
    (``config.toml``, ``config_1.toml``, ...), identical content is not stored
    twice.

    Parameters
    ----------
    workdir : Path
        Run directory (must exist).
    config : str | Path | None
        Path of the configuration file, ``None`` if none was given.
    """
    if config is None:
        return
    content = Path(config).read_bytes()
    # The copy is written completely to a temporary file and then linked to its
    # final name: a reader never sees a partial file, and of several jobs that
    # start together only one gets each name. A random name cannot collide with
    # the leftover of a dead process or with a process of another node.
    tmp = workdir / f".config.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "xb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        k = 0
        while True:
            target = workdir / ("config.toml" if k == 0 else f"config_{k}.toml")
            try:
                # os.link fails if the target exists: nothing is overwritten
                os.link(tmp, target)
                return
            except FileExistsError:
                if target.read_bytes() == content:
                    return
                k += 1
    finally:
        tmp.unlink(missing_ok=True)  # missing if open failed


def prepare_run(args: argparse.Namespace) -> tuple[Path, dict[str, Any], bool]:
    """Validate arguments, create the run directory and the manifest.

    Several jobs may start at the same time: the first to write the manifest wins,
    the others read it and continue as a restart with its seed and corrections.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.

    Returns
    -------
    workdir : Path
        Run directory.
    settings : dict
        Settings of the run (with the seed and the finite-size corrections of the
        manifest on a restart).
    restart : bool
        ``True`` if an existing manifest was found and matched.

    Raises
    ------
    ValueError
        If arguments are invalid or differ from an existing manifest.
    FileExistsError
        If the summary file already exists.
    """
    build_config(args)  # validation only, raises ValueError
    if args.n_mc_burnin == 0:
        # printed here, not per chain, so that it appears once per run
        print("Warning: --mcburnin 0, no burn-in is discarded.")
    workdir = Path(args.workdir)
    manifest = workdir / MANIFEST_NAME
    summary = _summary_path(workdir, args.output)
    if summary.exists():
        raise FileExistsError(
            f"Summary file {summary} exists: this run is complete, refusing to "
            "overwrite. Use a new --workdir or -o."
        )

    for _ in range(2):
        if manifest.exists():
            with open(manifest, encoding="utf-8") as f:
                stored = json.load(f)
            # a restart without --seed continues with the seed of the first start
            seed = args.seed if args.seed is not None else stored["seed"]
            settings = build_settings(args, seed)
            check_manifest(stored, settings)
            # the stored C_l, not the recomputed ones, so that the replay of the
            # chain uses exactly the numbers of the first start
            settings["fs_corrections"] = stored["fs_corrections"]
            archive_config(workdir, args.config)
            return workdir, settings, True

        # 128 random bits from the OS, as np.random.SeedSequence draws without a seed
        seed = int(args.seed) if args.seed is not None else secrets.randbits(128)
        settings = build_settings(args, seed)
        # created only now, so that invalid settings leave nothing on disk
        workdir.mkdir(parents=True, exist_ok=True)
        try:
            write_manifest(manifest, settings)
        except FileExistsError:
            continue  # another job was faster: continue as a restart from its manifest
        archive_config(workdir, args.config)
        return workdir, settings, False
    raise RuntimeError(f"Cannot create or read {manifest}.")  # pragma: no cover


def _summary_path(workdir: Path, output: str) -> Path:
    """Return the path of the combined summary file.

    Parameters
    ----------
    workdir : Path
        Run directory.
    output : str
        ``-o`` argument; relative paths are placed in the run directory.

    Returns
    -------
    Path
        Summary file path.
    """
    return workdir / output  # absolute ``output`` replaces the workdir


def _run_one_chain(
    chain: int, settings: dict[str, Any], workdir_str: str
) -> dict[str, Any]:
    """Run one chain and write its HDF5 file (top-level for pickling).

    Parameters
    ----------
    chain : int
        Chain index ``c``.
    settings : dict
        Manifest settings.
    workdir_str : str
        Run directory.

    Returns
    -------
    dict
        ``chain``, ``estimator`` (list), ``n_hits``, ``n_computed``. The
        counters count cache entries, so every replica of an evaluation counts
        once.

    Raises
    ------
    FileExistsError
        If ``chain_{c:03d}.hdf5`` exists (results are never overwritten).
    """
    workdir = Path(workdir_str)
    config = config_from_settings(settings)
    cache_dir = workdir / "cache" / f"chain_{chain:03d}"
    # The sampler only sees `forward(N, theta) -> D`. Cache, replicas and the
    # MD programs are behind this callable. Each chain has its own cache so that
    # processes never write to the same files; with one replica per level this
    # is the plain cached forward model.
    forward = ReplicatedForwardModel(
        lambda: make_inner_model(settings, cache_dir),
        cache_dir,
        dict(zip(config.molecules, config.replicas, strict=True)),
    )
    # one independent random number stream per chain, fixed by (seed, chain):
    # a restart replays the chain with the same random numbers
    rng = np.random.default_rng([settings["seed"], chain])

    if config.print_level == 1:
        # with several chains the debug output of the processes interleaves
        print(f"Chain {chain:03d}: start.")
    result = run_chain(config, forward, rng, settings["seed"])

    final = workdir / f"chain_{chain:03d}.hdf5"
    # A random name cannot collide with the leftover of a dead process or with a
    # process of another node that has the same id on a shared file system.
    tmp = workdir / f".chain_{chain:03d}.{uuid.uuid4().hex}.tmp.hdf5"
    try:
        write_results(tmp, result, config, {**settings, "chain": chain})
        with open(tmp, "rb") as written:
            os.fsync(written.fileno())  # the data are on disk before the file is linked
        # os.link fails if the final file exists: results are never overwritten
        os.link(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)  # missing if the writer failed before creating it
    return {
        "chain": chain,
        "estimator": result.estimator.tolist(),
        "n_hits": forward.n_hits,
        "n_computed": forward.n_computed,
    }


def run_chains(
    workdir: Path, settings: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Run all unfinished chains concurrently.

    Chains whose HDF5 file already exists are not rerun. A failing chain does
    not stop the others; failures are reported after all chains ended.

    Several chains run in worker processes started with the ``spawn``
    method. The platform default would make the environment of a worker
    depend on the Python version: since Python 3.14 the default on Linux is
    ``forkserver``, whose workers keep the environment from the moment the
    fork server was started (the first use of ``forkserver`` in the process),
    so a ``PATH`` changed later would not reach them.

    Parameters
    ----------
    workdir : Path
        Run directory.
    settings : dict
        Manifest settings.

    Returns
    -------
    results : list[dict]
        Per finished chain (ordered by chain index) the dictionary of
        :func:`_run_one_chain`.
    failed : dict[int, str]
        Chain index and error message of every chain that raised.
    """
    n_chains = settings["n_chains"]
    done: dict[int, dict[str, Any]] = {}
    todo = []
    for c in range(n_chains):
        path = workdir / f"chain_{c:03d}.hdf5"
        if path.exists():
            print(f"Chain {c:03d}: finished in an earlier run, skipping.")
            done[c] = load_finished_chain(path, c)
        else:
            todo.append(c)

    failed: dict[int, str] = {}
    if len(todo) == 1:
        # no process pool for a single chain: simpler errors, easier debugging
        try:
            res = _run_one_chain(todo[0], settings, str(workdir))
            done[todo[0]] = res
        except Exception as exc:  # noqa: BLE001 - reported below, not swallowed
            print(f"Chain {todo[0]:03d} failed: {exc!r}")
            failed[todo[0]] = repr(exc)
    elif todo:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(todo), mp_context=ctx) as pool:
            futures = {
                pool.submit(_run_one_chain, c, settings, str(workdir)): c for c in todo
            }
            for fut in as_completed(futures):
                c = futures[fut]
                try:
                    done[c] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Chain {c:03d} failed: {exc!r}")
                    failed[c] = repr(exc)

    for c in sorted(done):
        r = done[c]
        print(
            f"Chain {c:03d}: {r['n_hits']} evaluations from cache, "
            f"{r['n_computed']} computed."
        )
    return [done[c] for c in sorted(done)], failed


def markov_chain_eval(args: argparse.Namespace) -> int:
    """Run (or restart) the MFDA-MCMC algorithm with one or several chains.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.

    Returns
    -------
    int
        Exit code, ``0`` for success.

    Raises
    ------
    ValueError
        If the arguments are invalid or differ from the manifest of the run
        directory.
    FileExistsError
        If the summary file already exists.
    RuntimeError
        If at least one chain failed. Finished chains and the cache are kept;
        resubmitting the same command continues the run.
    """
    workdir, settings, restart = prepare_run(args)
    print(f"Random seed: {settings['seed']}")
    print(
        f"{'Restarting' if restart else 'Starting'} run in {workdir} "
        f"with {settings['n_chains']} chain(s)."
    )

    results, failed = run_chains(workdir, settings)
    if failed:
        msgs = "; ".join(f"chain {c:03d}: {m}" for c, m in sorted(failed.items()))
        raise RuntimeError(
            f"{len(failed)} chain(s) failed ({msgs}). Finished chains and cached "
            "evaluations are kept; rerun the same command to continue."
        )

    config = config_from_settings(settings)
    combined = write_summary(_summary_path(workdir, args.output), results, settings)
    ests = np.array([r["estimator"] for r in results])
    for r in results:
        e = r["estimator"]
        print(
            f"Chain {r['chain']:03d} estimator (eps, sig, q): {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}"
        )
    print(
        f"\nMFDA-MCMC estimator (mean of {len(ests)} chain(s)): "
        f"{combined[0]:.6f} {combined[1]:.6f} {combined[2]:.6f}"
    )
    if len(ests) > 1:
        sd = ests.std(axis=0, ddof=1)
        print(
            f"Between-chain standard deviation:        "
            f"{sd[0]:.6f} {sd[1]:.6f} {sd[2]:.6f}"
        )
    print(f"Levels: {config.n_levels}; results in {workdir}")
    return 0


def cpus_per_level(args: argparse.Namespace) -> list[tuple[int, int, int]]:
    """Return the molecules, replicas and CPUs per MD run of every level.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments (``n_molecules``, ``n_replicas``).

    Returns
    -------
    list[tuple[int, int, int]]
        Per level (level 1 first) ``(N_l, R_l, calc_cpus(N_l))``: one forward
        evaluation on level ``l`` runs ``R_l`` MD simulations (replicas) at the
        same time, each on ``calc_cpus(N_l)`` cores.

    Raises
    ------
    ValueError
        If ``--molecules`` is missing or the number of replicas differs from
        the number of levels.
    """
    molecules = as_int_list(args.n_molecules)
    if not molecules:
        raise ValueError("--molecules is required.")
    return [
        (n, m, calc_cpus(n))
        for n, m in zip(molecules, resolve_replicas(args), strict=True)
    ]


def required_cpus(args: argparse.Namespace) -> int:
    """Return the number of CPUs needed at the peak of a run.

    A chain evaluates one level at a time, and all replicas of that evaluation
    run concurrently. The peak of one chain is therefore the largest
    ``R_l * calc_cpus(N_l)`` over the levels, and all chains may reach it at
    the same time.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments (``n_molecules``, ``n_chains``, ``n_replicas``).

    Returns
    -------
    int
        ``chains * max_l(R_l * calc_cpus(N_l))``. Without replicas this is
        ``chains * calc_cpus(N_1)`` with ``N_1`` the largest molecule number.
        For example, ``--molecules 1024 128 32 --replicas 4 1 1 --chains 3``
        needs ``3 * max(4 * 8, 1 * 2, 1 * 1) = 96`` cores, which is one node of
        Marvin (96 cores). ``mfda-ncpu`` prints this number; a run that needs
        more cores than one node has is spread over several nodes by
        ``mfda-jobscript``.

    Raises
    ------
    ValueError
        If ``--molecules`` is missing or the number of replicas differs from
        the number of levels.
    """
    peak = max(m * cpus for _, m, cpus in cpus_per_level(args))
    return int(args.n_chains) * peak


def mfda_ncpu(args: argparse.Namespace) -> int:
    """Print the number of CPUs to request in the job script.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.

    Returns
    -------
    int
        Exit code ``0``.

    Raises
    ------
    ValueError
        If ``--molecules`` is missing or the number of replicas differs from
        the number of levels.
    """
    # only the number goes to stdout so that it can be used in shell scripts
    print(required_cpus(args))
    return 0


def mfda_smoke(args: argparse.Namespace) -> int:
    """Run exactly one forward evaluation at the OPC3 parameters (no MCMC).

    Meant to test fftool, packmol, LAMMPS, TRAVIS and msdiff before a long run.
    The evaluation is stored in ``<workdir>/smoke/`` like any cached evaluation.
    An evaluation that is already cached is not recomputed. With
    ``--replicas M`` the evaluation consists of ``M`` concurrent replicas, as
    in a chain, which tests that the allocation can run them side by side.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments; ``--molecules`` must be a single value.

    Returns
    -------
    int
        Exit code ``0``.

    Raises
    ------
    ValueError
        If ``--molecules`` is not exactly one value, or ``--replicas`` is given
        with another number of values.
    """
    molecules = as_int_list(args.n_molecules)
    if len(molecules) != 1:
        raise ValueError("mfda-smoke needs exactly one value for --molecules.")
    n = molecules[0]
    if args.forward_model != "md":
        print("Warning: --forward-model is not 'md', this tests nothing external.")

    settings = {
        "forward_model": args.forward_model,
        "orthoboxy": bool(args.orthoboxy),
        "lammps_cmd": args.lammps_cmd,
    }
    (n_replicas,) = resolve_replicas(args)
    cache_dir = Path(args.workdir) / "smoke"
    forward = ReplicatedForwardModel(
        lambda: make_inner_model(settings, cache_dir), cache_dir, {n: n_replicas}
    )
    theta = PRIOR_MEANS.copy()
    start = time.perf_counter()
    d = forward(n, theta)
    wall = time.perf_counter() - start
    source = "cache" if forward.n_computed == 0 else "computed"
    if n_replicas > 1:
        source = f"mean of {n_replicas} replicas, {forward.n_computed} computed"
    print(f"N = {n}, theta = {theta.tolist()} (OPC3)")
    print(f"D = {d:.6f} 1e-9 m^2/s ({source}, {wall:.1f} s)")
    for entry in forward.entry_dirs(n, theta):
        print(f"Evaluation directory: {entry}")
    return 0
