"""Cluster-independent job scripts for MFDA runs.

Technical side. This module writes the batch script that starts a
``markov-chain`` run on a cluster (``mfda-jobscript``). It contains no part of
the algorithm; of the run settings it only needs the number of cores.

A cluster is described by a small TOML profile (``data/clusters/<name>.toml``)
holding the scheduler header values, the environment setup and the LAMMPS launch
commands (one for runs on one node, optionally one for runs on several nodes).
The job script itself comes from one template per scheduler
(``data/jobscript_<scheduler>.sh.template``). Adding a cluster therefore means
adding one TOML file (or passing ``--cluster-file``).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import shlex
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..argparser import parse_args, parser
from ..argparser.argparser import DEFAULT_WORKDIR, WORKDIR_DEFAULTS
from .arguments import build_config
from .run_manager import cpus_per_level, required_cpus

_DATA_DIR = Path(__file__).parent / "data"

#: Schedulers with a job script template.
SUPPORTED_SCHEDULERS = ("slurm",)


@dataclass(frozen=True)
class ClusterProfile:
    """Description of a cluster, read from a TOML profile.

    Parameters
    ----------
    name : str
        Profile name (used in the default output file name).
    scheduler : str
        Batch scheduler, one of `SUPPORTED_SCHEDULERS`.
    cores_per_node : int
        Cores of one node. A run that needs no more cores than this shares one
        node; a larger run is spread over several nodes, each MD run on one node
        (see `node_layout`).
    header : dict[str, Any]
        Scheduler specific values (the ``[slurm]`` table for Slurm).
    setup : str
        Shell snippet that prepares the environment (modules, conda, PATH).
    lammps_cmd : str
        LAMMPS launch command with the placeholders ``{ncpu}`` and ``{input}``,
        used when the run fits on one node.
    lammps_cmd_multi_node : str
        LAMMPS launch command with the same placeholders, used when the run needs
        more than one node; it must place each MD run on a single node. Empty if
        the cluster has no such command.
    """

    name: str
    scheduler: str
    cores_per_node: int
    header: dict[str, Any] = field(default_factory=dict)
    setup: str = ""
    lammps_cmd: str = ""
    lammps_cmd_multi_node: str = ""


def load_profile(
    cluster: str | None = None, cluster_file: str | Path | None = None
) -> ClusterProfile:
    """Load a built-in cluster profile or a profile file.

    Parameters
    ----------
    cluster : str, optional
        Name of a built-in profile in ``data/clusters/``.
    cluster_file : str or Path, optional
        Path of a profile file (alternative to ``cluster``).

    Returns
    -------
    ClusterProfile
        The validated profile.

    Raises
    ------
    ValueError
        If neither or both of ``cluster`` and ``cluster_file`` are given, the
        built-in profile does not exist, or the profile is invalid (unknown
        scheduler, missing keys, a LAMMPS command without placeholders).
    FileNotFoundError
        If ``cluster_file`` does not exist.
    """
    if (cluster is None) == (cluster_file is None):
        raise ValueError("Give exactly one of --cluster and --cluster-file.")
    if cluster_file is not None:
        path = Path(cluster_file)
        name = path.stem
    else:
        name = str(cluster)
        path = _DATA_DIR / "clusters" / f"{name}.toml"
        if not path.is_file():
            known = sorted(p.stem for p in (_DATA_DIR / "clusters").glob("*.toml"))
            raise ValueError(f"Unknown cluster '{name}', built-in clusters: {known}.")
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Cannot parse cluster profile {path}: {exc}") from exc

    scheduler = data.get("scheduler")
    if scheduler not in SUPPORTED_SCHEDULERS:
        raise ValueError(
            f"Unsupported scheduler {scheduler!r} in {path}, "
            f"supported: {list(SUPPORTED_SCHEDULERS)}."
        )
    cores = data.get("cores_per_node")
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise ValueError(f"'cores_per_node' in {path} must be a positive integer.")
    header = data.get(scheduler, {})
    for key in ("partition", "time"):
        if key not in header:
            raise ValueError(f"Missing '{key}' in table [{scheduler}] of {path}.")
    lammps = data.get("lammps", {})
    cmd = lammps.get("cmd", "")
    cmd_multi_node = lammps.get("cmd_multi_node", "")
    for key, value in (("cmd", cmd), ("cmd_multi_node", cmd_multi_node)):
        # cmd_multi_node is optional: an empty value means "not available"
        if (key == "cmd" or value) and not ("{ncpu}" in value and "{input}" in value):
            raise ValueError(
                f"[lammps] {key} in {path} must contain the placeholders "
                "{ncpu} and {input}."
            )
    return ClusterProfile(
        name=name,
        scheduler=scheduler,
        cores_per_node=cores,
        header=dict(header),
        setup=str(data.get("environment", {}).get("setup", "")).strip("\n"),
        lammps_cmd=cmd,
        lammps_cmd_multi_node=cmd_multi_node,
    )


def node_layout(
    levels: list[tuple[int, int, int]], chains: int, cores_per_node: int
) -> tuple[int, int]:
    """Return the number of nodes and the tasks per node of an MFDA run.

    Each MD run must fit on one node as a whole, and at the peak all chains may
    be on the same level. The result is the smallest number of nodes and, for
    this number, the smallest tasks per node ``t`` such that for every level
    ``l``: ``nodes * (t // cpus_l) >= chains * R_l`` and ``t <= cores_per_node``.
    ``R_l`` is the number of replicas of the level.

    For example, 12 chains with ``R_l = 10`` on every level and
    ``--molecules 1024 128 32`` need 120 runs of 8 cores on level 1, which gives
    10 nodes with 96 tasks each (on a node with 96 cores).

    Parameters
    ----------
    levels : list[tuple[int, int, int]]
        Per level ``(N_l, R_l, cpus_l)``, see
        :func:`~.run_manager.cpus_per_level`.
    chains : int
        Number of Markov chains.
    cores_per_node : int
        Cores of one node.

    Returns
    -------
    tuple[int, int]
        ``(nodes, tasks_per_node)``.

    Raises
    ------
    ValueError
        If one MD run alone needs more cores than a node has.
    """
    largest = max(cpus for _, _, cpus in levels)
    if largest > cores_per_node:
        raise ValueError(
            f"One MD run needs {largest} cores, a node has {cores_per_node}."
        )
    nodes = 1
    while True:
        # runs per node needed on level l: ceil(chains * R_l / nodes)
        tasks = max(cpus * math.ceil(chains * m / nodes) for _, m, cpus in levels)
        if tasks <= cores_per_node:
            return nodes, tasks
        nodes += 1


def _slurm_header(
    profile: ClusterProfile,
    ntasks: int,
    job_name: str,
    layout: tuple[int, int] | None = None,
) -> str:
    """Return the ``#SBATCH`` lines of a Slurm job script.

    Parameters
    ----------
    profile : ClusterProfile
        Cluster profile (``[slurm]`` table in ``header``).
    ntasks : int
        Number of MPI tasks (all on one node); ignored if ``layout`` is given.
    job_name : str
        Slurm job name.
    layout : tuple[int, int], optional
        ``(nodes, tasks_per_node)`` of a run on several nodes. Default: one
        node with ``ntasks`` tasks.

    Returns
    -------
    str
        The header lines joined by newlines.
    """
    h = profile.header
    lines = [f"#SBATCH --partition={h['partition']}"]
    if "account" in h:
        lines.append(f"#SBATCH --account={h['account']}")
    if layout is None:
        # one node: every chain starts its own mpirun (one per replica) from
        # the same allocation
        lines += [f"#SBATCH --ntasks={ntasks}", "#SBATCH --nodes=1"]
    else:
        nodes, tasks_per_node = layout
        lines += [
            f"#SBATCH --nodes={nodes}",
            f"#SBATCH --ntasks-per-node={tasks_per_node}",
        ]
    lines += [
        f"#SBATCH --time={h['time']}",
        f"#SBATCH --job-name={job_name}",
    ]
    lines += [f"#SBATCH {opt.removeprefix('#SBATCH ')}" for opt in h.get("extra", [])]
    return "\n".join(lines)


def render_jobscript(
    profile: ClusterProfile,
    ntasks: int,
    job_name: str,
    run_toml: Path,
    set_lammps_cmd: bool,
    template: str | None = None,
    layout: tuple[int, int] | None = None,
    lammps_cmd: str | None = None,
) -> str:
    """Fill the job script template of the scheduler of ``profile``.

    Parameters
    ----------
    profile : ClusterProfile
        Cluster profile.
    ntasks : int
        Number of MPI tasks (all on one node); ignored if ``layout`` is given.
    job_name : str
        Job name.
    run_toml : Path
        Absolute path of the run TOML passed to ``markov-chain``.
    set_lammps_cmd : bool
        Whether to add ``--lammps-cmd`` from the profile (``False`` if the run
        TOML sets ``lammps_cmd`` itself).
    template : str, optional
        File name of the template in ``data/``. Default: the MFDA template of the
        scheduler (``jobscript_<scheduler>.sh.template``). The MFMC job script uses
        ``jobscript_<scheduler>_mfmc.sh.template``.
    layout : tuple[int, int], optional
        ``(nodes, tasks_per_node)`` of a run on several nodes. Default: one node.
    lammps_cmd : str, optional
        LAMMPS command for ``--lammps-cmd``. Default: ``profile.lammps_cmd``.

    Returns
    -------
    str
        The job script.
    """
    template_name = template or f"jobscript_{profile.scheduler}.sh.template"
    text = (_DATA_DIR / template_name).read_text()
    option = ""
    if set_lammps_cmd:
        cmd = profile.lammps_cmd if lammps_cmd is None else lammps_cmd
        option = f" \\\n    --lammps-cmd {shlex.quote(cmd)}"
    # plain replace (not str.format): the setup snippet contains shell braces
    return (
        text.replace(
            "@SBATCH_HEADER@", _slurm_header(profile, ntasks, job_name, layout)
        )
        .replace("@ENVIRONMENT_SETUP@", profile.setup)
        .replace("@RUN_TOML@", shlex.quote(str(run_toml)))
        .replace("@LAMMPS_OPTION@", option)
    )


#: Options of the helper command itself; they are not run options of the job.
_HELPER_OPTIONS = ("algorithm", "cluster", "cluster_file", "jobscript", "config")


def parse_job_args(
    args: argparse.Namespace,
    run_algorithm: str,
    run_toml: Path,
    profile: ClusterProfile,
    set_lammps_cmd: bool,
) -> argparse.Namespace:
    """Parse the command line that the job script runs.

    The job script runs ``mfwater -a <run_algorithm> -c <run_toml>``, plus
    ``--lammps-cmd`` of the profile if the run TOML does not set it. This function
    parses exactly that command line, so that everything the job would reject
    (a TOML without ``forward-model``, an ``algorithm`` key that names the helper)
    is reported now and not on the cluster. The result, not the command line of
    the helper, defines the job name and the number of tasks. A run option that
    only the command line of the helper carries does not reach the job; it is
    refused. The ``--lammps-cmd`` of a run on several nodes differs from the one
    parsed here, but only in its text.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the helper command.
    run_algorithm : str
        Algorithm the job runs (``markov-chain`` or ``mfmc-run``).
    run_toml : Path
        Absolute path of the run TOML.
    profile : ClusterProfile
        Cluster profile, whose ``lammps_cmd`` the job would pass.
    set_lammps_cmd : bool
        Whether the job script passes ``--lammps-cmd``.

    Returns
    -------
    argparse.Namespace
        The arguments of the job.

    Raises
    ------
    ValueError
        If the parser rejects the job command line, or a run option is given on the
        command line of the helper and not in the run TOML.
    """
    argv = ["-a", run_algorithm, "-c", str(run_toml)]
    if set_lammps_cmd:
        argv += ["--lammps-cmd", profile.lammps_cmd]
    job_parser = parser()
    message = io.StringIO()
    try:
        with contextlib.redirect_stderr(message):
            job_args = parse_args(job_parser, argv)
    except SystemExit:
        raise ValueError(
            f"the job script would run 'mfwater {shlex.join(argv)}', which the "
            f"parser rejects: {message.getvalue().strip().splitlines()[-1]} "
            "All settings of the run must be in the run TOML."
        ) from None

    # The helper and the job differ legitimately in the default workdir (the default
    # depends on the algorithm) and in --lammps-cmd (set from the profile). The
    # helper namespace already holds the run TOML merged in, so a --lammps-cmd that
    # differs from the default while the TOML has none comes from the helper command
    # line and would be replaced by the profile's command in the job.
    reference = dict(vars(job_args))
    if set_lammps_cmd:
        reference["lammps_cmd"] = job_parser.get_default("lammps_cmd")
    if args.workdir == WORKDIR_DEFAULTS.get(args.algorithm, DEFAULT_WORKDIR):
        reference["workdir"] = args.workdir
    # the option name of an attribute (``n_molecules`` is ``--molecules``)
    flags = {
        action.dest: action.option_strings[-1]
        for action in job_parser._actions
        if action.option_strings
    }
    cli_only = sorted(
        flags[key]
        for key, value in vars(args).items()
        if key not in _HELPER_OPTIONS and value != reference[key]
    )
    if cli_only:
        raise ValueError(
            "the job script runs only the run TOML, so these options of the command "
            f"line would not reach the job: {', '.join(cli_only)}. "
            f"Put them into {run_toml.name}."
        )
    return job_args


def mfda_jobscript(args: argparse.Namespace) -> int:
    """Write a batch job script for an MFDA run described by a run TOML.

    The run settings are those of the job command line
    (:func:`parse_job_args`), validated with :func:`build_config`; the number of
    tasks is the peak of the run (:func:`~.run_manager.required_cpus`:
    ``chains * max_l(R_l * calc_cpus(N_l))``). If the peak fits on one
    node, the script asks for one node and uses the ``cmd`` of the profile. If
    not, and the profile has ``[lammps] cmd_multi_node``, the script asks for the
    nodes and tasks per node of :func:`node_layout` and uses that command, which
    places every MD run on one node. A ``lammps_cmd`` in the run TOML wins in
    both cases; then a warning is printed if several nodes are needed. The job
    name is the basename of ``--workdir``. If the run TOML does not set
    ``lammps_cmd``, ``--lammps-cmd`` is taken from the cluster profile.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (``config`` is the run TOML, ``cluster`` or
        ``cluster_file``, optional ``jobscript``).

    Returns
    -------
    int
        Exit code ``0``.

    Raises
    ------
    ValueError
        If ``-c`` is missing, the cluster profile or the run settings are
        invalid, the job command line is rejected by the parser, a run option is
        not in the run TOML, or the tasks do not fit on one node and the profile has no
        ``cmd_multi_node``.
    FileExistsError
        If the output file exists (it is never overwritten).
    """
    if args.config is None:
        raise ValueError("mfda-jobscript needs the run settings: -c run.toml.")
    profile = load_profile(args.cluster, args.cluster_file)
    run_toml = Path(args.config).resolve()
    with open(run_toml, "rb") as f:
        run_keys = {k.replace("-", "_") for k in tomllib.load(f)}
    set_cmd = "lammps_cmd" not in run_keys
    job = parse_job_args(args, "markov-chain", run_toml, profile, set_cmd)
    build_config(job)  # raises on invalid algorithm settings
    ntasks = required_cpus(job)
    layout = None
    if ntasks > profile.cores_per_node:
        if not profile.lammps_cmd_multi_node:
            levels = ", ".join(
                f"N={n}: {m} x {cpus} = {m * cpus}"
                for n, m, cpus in cpus_per_level(job)
            )
            raise ValueError(
                f"{ntasks} tasks do not fit on one node of '{profile.name}' "
                f"({profile.cores_per_node} cores). The peak of the run is "
                f"{int(job.n_chains)} chain(s) x {ntasks // int(job.n_chains)} "
                "cores, the largest product of replicas and CPUs per MD run over "
                f"the levels ({levels}). The profile has no multi-node command: "
                "add [lammps] cmd_multi_node to it, or reduce --chains or "
                "--replicas."
            )
        layout = node_layout(
            cpus_per_level(job), int(job.n_chains), profile.cores_per_node
        )

    job_name = Path(job.workdir).resolve().name
    if layout is not None and not set_cmd:
        print(
            f"Warning: {run_toml.name} sets lammps_cmd and the run needs "
            f"{layout[0]} nodes: this command must place each MD run on a "
            "single node."
        )
    text = render_jobscript(
        profile,
        ntasks,
        job_name,
        run_toml,
        set_cmd,
        layout=layout,
        lammps_cmd=profile.lammps_cmd_multi_node if layout else None,
    )

    out = Path(args.jobscript or f"run-mfda-{profile.name}.sh")
    # mode "x" fails if the file exists: never overwrite a job script
    with open(out, "x", encoding="utf-8") as f:
        f.write(text)
    if layout is None:
        size = f"{ntasks} tasks"
    else:
        size = f"{layout[0]} nodes x {layout[1]} tasks per node"
    print(f"Wrote {out} ({size}, job name '{job_name}').")
    return 0
