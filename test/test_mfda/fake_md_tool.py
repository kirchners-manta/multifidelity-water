"""Stand-in for the external programs of the MD forward model (no real MD).

The MD forward model starts fftool, packmol, LAMMPS, TRAVIS and msdiff as child
processes. Tests that need real processes (replicas running concurrently inside
a chain worker) put small wrapper scripts with these names on ``PATH``; each
wrapper runs this file as ``python fake_md_tool.py <role> <arguments>``, see
:func:`install`. Only the standard library is imported, so a call is cheap.

The fake LAMMPS (``lmp``) role does three things:

* It derives the diffusion coefficient from the velocity seed of the input
  file, ``D = 2 + (seed mod 1000) / 1000`` in 1e-9 m^2/s, so that replicas of
  one evaluation give different, predictable values (see :func:`fake_d`).
* It writes one record per call to ``$FAKE_MD_LOG`` (start and end time, seed,
  process ids).
* It waits until as many LAMMPS processes of the *same evaluation* are active
  as ``$FAKE_MD_PARTIES`` requests for the number of molecules (for example
  ``"64=2,32=3"``). Replicas that run one after the other never reach this
  number; the call then fails after ``$FAKE_MD_TIMEOUT`` seconds. A test that
  passes therefore proves that the replicas ran at the same time, without
  relying on measured run times.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

#: Programs replaced by :func:`install`; ``fakelmp`` is the LAMMPS command.
ROLES = ("fftool", "packmol", "fakelmp", "travis", "msdiff")

#: LAMMPS command template for ``--lammps-cmd``.
LAMMPS_CMD = "fakelmp {ncpu} {input}"

MSDIFF_HEADER = " Species, D_0 / 10^-12 m^2/s,        delta_D, K / 10^-12 m^2/s\n"


def fake_d(velocity_seed: int) -> float:
    """Return the diffusion coefficient of the fake MD in 1e-9 m^2/s.

    Parameters
    ----------
    velocity_seed : int
        Velocity seed of the LAMMPS input.

    Returns
    -------
    float
        ``2 + (seed mod 1000) / 1000``.
    """
    return (2000 + velocity_seed % 1000) / 1000.0


def fake_wall_seconds(velocity_seed: int) -> int:
    """Return the wall time the fake LAMMPS writes to its log, in seconds.

    Parameters
    ----------
    velocity_seed : int
        Velocity seed of the LAMMPS input.

    Returns
    -------
    int
        ``1 + seed mod 50``: differs between replicas, so that a cost stored
        with the wrong replica is detected.
    """
    return 1 + velocity_seed % 50


def install(
    bin_dir: Path, log_dir: Path, parties: dict[int, int], timeout: float = 60.0
) -> dict[str, str]:
    """Write the wrapper scripts and return the environment for the fake MD.

    Parameters
    ----------
    bin_dir : Path
        Directory receiving one executable wrapper per entry of ``ROLES``.
    log_dir : Path
        Directory receiving the records of the fake LAMMPS.
    parties : dict[int, int]
        Number of LAMMPS processes of one evaluation that must be active at
        the same time, per number of molecules.
    timeout : float, optional
        Seconds a fake LAMMPS waits for the others before it fails.

    Returns
    -------
    dict[str, str]
        Environment variables to set (``PATH`` is extended by ``bin_dir``).
    """
    bin_dir.mkdir()
    log_dir.mkdir()
    for role in ROLES:
        wrapper = bin_dir / role
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" {role} "$@"\n'
        )
        wrapper.chmod(0o755)
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_MD_LOG": str(log_dir),
        "FAKE_MD_PARTIES": ",".join(f"{n}={m}" for n, m in parties.items()),
        "FAKE_MD_TIMEOUT": str(timeout),
    }


def read_records(log_dir: Path) -> list[dict[str, Any]]:
    """Return the records of all finished fake LAMMPS calls.

    Parameters
    ----------
    log_dir : Path
        The ``log_dir`` given to :func:`install`.

    Returns
    -------
    list[dict]
        One dictionary per call: ``evaluation`` (identifier shared by the
        replicas of one evaluation), ``chain``, ``n``, ``seed``, ``ncpu``,
        ``entry`` (cache directory), ``pid``, ``ppid``, ``start``, ``end``.
    """
    return [json.loads(p.read_text()) for p in sorted(log_dir.glob("lmp_*.json"))]


def _wait_for_parties(group: Path, parties: int, timeout: float) -> None:
    """Block until ``parties`` fake LAMMPS processes joined the same evaluation.

    Parameters
    ----------
    group : Path
        Directory of the evaluation; every process adds one file to it.
    parties : int
        Number of processes that must be present.
    timeout : float
        Seconds to wait before giving up.

    Raises
    ------
    SystemExit
        If fewer than ``parties`` processes arrived within ``timeout``.
    """
    group.mkdir(parents=True, exist_ok=True)
    (group / str(os.getpid())).write_text("")
    deadline = time.monotonic() + timeout
    # files are never removed, so the count cannot drop below ``parties`` again
    while len(list(group.iterdir())) < parties:
        if time.monotonic() > deadline:
            sys.exit(f"fake LAMMPS: fewer than {parties} concurrent runs in {group}")
        time.sleep(0.01)


def _lammps(args: list[str]) -> None:
    """Fake LAMMPS: wait for the replicas, then write trajectory, log and record.

    Parameters
    ----------
    args : list[str]
        ``[ncpu, input file]`` as formatted from ``LAMMPS_CMD``.
    """
    start = time.time()
    ncpu, input_file = int(args[0]), Path(args[1])
    text = input_file.read_text()
    match = re.search(r"^velocity all create \S+ (\d+)$", text, flags=re.MULTILINE)
    if match is None:
        sys.exit(f"fake LAMMPS: no velocity seed in {input_file}")
    seed = int(match.group(1))
    # working directory: <cache>/chain_{c}/N{n}/{key_hash}/attempt_{k}/simout
    entry = Path.cwd().parents[1]
    chain, n = entry.parents[1].name, int(entry.parent.name[1:])
    # replicas of one evaluation differ only in the seed line of the input
    same = text.replace(match.group(0), "")
    evaluation = f"{chain}_N{n}_{hashlib.sha256(same.encode()).hexdigest()[:16]}"

    log_dir = Path(os.environ["FAKE_MD_LOG"])
    wanted = dict(
        pair.split("=") for pair in os.environ["FAKE_MD_PARTIES"].split(",") if pair
    )
    parties = int(wanted.get(str(n), 1))
    if parties > 1:
        _wait_for_parties(
            log_dir / "active" / evaluation,
            parties,
            float(os.environ["FAKE_MD_TIMEOUT"]),
        )

    Path("prod.lammpstrj").write_text("traj")
    Path("fake_seed.txt").write_text(str(seed))
    minutes, seconds = divmod(fake_wall_seconds(seed), 60)
    Path("log.lammps").write_text(
        f"Loop time of 1.0 on {ncpu} procs for 1000 steps with 3 atoms\n"
        f"Total wall time: 0:{minutes:02d}:{seconds:02d}\n"
    )
    record = {
        "evaluation": evaluation,
        "chain": chain,
        "n": n,
        "seed": seed,
        "ncpu": ncpu,
        "entry": str(entry),
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "start": start,
        "end": time.time(),
    }
    (log_dir / f"lmp_{os.getpid()}_{time.time_ns()}.json").write_text(
        json.dumps(record)
    )


def main(argv: list[str]) -> None:
    """Act as one of the external programs in the current directory.

    Parameters
    ----------
    argv : list[str]
        ``[role, *arguments]``; ``role`` is one of ``ROLES``.
    """
    role, args = argv[0], argv[1:]
    if role == "fftool":
        if "--lmp" in args:
            Path("data.lmp").write_text("data")
        else:
            Path("pack.inp").write_text(
                "tolerance 2.0\ninside box 0.0 0.0 0.0 10.0 10.0 10.0\n"
            )
    elif role == "fakelmp":
        _lammps(args)
    elif role == "travis":
        Path("msd_H2O_#2.csv").write_text("msd")
    elif role == "msdiff":
        if "--version" in args:
            print("msdiff fake")
            return
        # working directory: .../attempt_{k}/msd
        seed = int(Path("../simout/fake_seed.txt").read_text())
        Path("msdiff_out.csv").write_text(
            MSDIFF_HEADER + f"       1, {fake_d(seed) * 1000:18.6f},       0.000100,"
            "         0.000000\n"
        )
    # packmol: reads its input from stdin and writes nothing the pipeline needs


if __name__ == "__main__":
    main(sys.argv[1:])
