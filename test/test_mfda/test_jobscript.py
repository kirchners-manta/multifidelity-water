"""Tests of the cluster-independent job script generation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

from mfwater.algo_mfda.jobscript import load_profile, mfda_jobscript, node_layout
from mfwater.argparser import parse_args, parser
from mfwater.cli import console_entry_point

RUN_TOML = """\
forward_model = "md"
workdir = "{workdir}"
chains = 2
molecules = [64, 32]
likelihood_widths = [0.0, 0.0]
fs_correction = "none"
mcchainlength = 10
mcsubchainlength = 2
mcburnin = 2
"""

PROFILE = """\
scheduler = "slurm"
cores_per_node = {cores}
[slurm]
partition = "testpart"
account = "acc"
time = "01:00:00"
extra = ["--mem-per-cpu=2G"]
[environment]
setup = "module load fake\\nexport FOO=${{BAR}}"
[lammps]
cmd = "srun -n {{ncpu}} lmp -i {{input}}"
{multi}"""

MULTI_CMD = 'cmd_multi_node = "srun -N1 -n {ncpu} lmp -i {input}"\n'


@pytest.fixture(autouse=True)
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in an empty directory so that default output files are isolated."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_inputs(
    tmp: Path, cores: int = 96, extra_run: str = "", multi: bool = False
) -> tuple[Path, Path]:
    """Write a run TOML and a cluster profile, return their paths."""
    run = tmp / "run.toml"
    run.write_text(RUN_TOML.format(workdir="./myrun") + extra_run)
    cluster = tmp / "testcluster.toml"
    cluster.write_text(PROFILE.format(cores=cores, multi=MULTI_CMD if multi else ""))
    return run, cluster


def parse(run: Path, cluster: Path, *extra: str) -> argparse.Namespace:
    """Parse the mfda-jobscript command line."""
    return parse_args(
        parser(),
        [
            "-a",
            "mfda-jobscript",
            "-c",
            str(run),
            "--cluster-file",
            str(cluster),
            *extra,
        ],
    )


def test_generated_script(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    assert mfda_jobscript(parse(run, cluster)) == 0
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert text.startswith("#!/bin/bash\n")
    for line in (
        "#SBATCH --partition=testpart",
        "#SBATCH --account=acc",
        "#SBATCH --ntasks=",
        "#SBATCH --nodes=1",
        "#SBATCH --time=01:00:00",
        "#SBATCH --job-name=myrun",
        "#SBATCH --mem-per-cpu=2G",
        "module load fake",
        "export FOO=${BAR}",
        "export PYTHONUNBUFFERED=1",
        f"-a markov-chain -c {run.resolve()}",
        "--lammps-cmd 'srun -n {ncpu} lmp -i {input}'",
    ):
        assert line in text
    # 2 chains x calc_cpus(64) tasks
    ntasks = int(
        next(ln for ln in text.splitlines() if "--ntasks=" in ln).split("=")[1]
    )
    assert ntasks % 2 == 0 and ntasks >= 2
    assert "@" not in text.replace("${", "")  # no unfilled placeholder


def test_builtin_marvin_profile() -> None:
    p = load_profile("marvin")
    assert p.scheduler == "slurm"
    assert p.cores_per_node == 96
    assert p.header["partition"] == "intelsr_long"
    assert "module load LAMMPS" in p.setup


def test_jobscript_option_and_cli(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    out = in_tmp / "custom.sh"
    argv = [
        "-a",
        "mfda-jobscript",
        "-c",
        str(run),
        "--cluster-file",
        str(cluster),
        "--jobscript",
        str(out),
    ]
    assert console_entry_point(argv) == 0
    assert out.exists()


def test_refuses_overwrite(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    out = in_tmp / "existing.sh"
    out.write_text("keep me")
    with pytest.raises(FileExistsError):
        mfda_jobscript(parse(run, cluster, "--jobscript", str(out)))
    assert out.read_text() == "keep me"


def test_unknown_scheduler(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    cluster.write_text(PROFILE.format(cores=96, multi="").replace("slurm", "pbs"))
    with pytest.raises(ValueError, match="slurm"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_unknown_builtin_cluster() -> None:
    with pytest.raises(ValueError, match="marvin"):
        load_profile("nonexistent")


def test_ntasks_exceeds_node(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp, cores=1)
    with pytest.raises(ValueError, match="do not fit"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_ntasks_count_the_replicas(in_tmp: Path) -> None:
    # 2 chains x max(3 replicas x calc_cpus(64) = 6, 1 x calc_cpus(32) = 1)
    run, cluster = write_inputs(in_tmp, extra_run="replicas = [3, 1]\n")
    mfda_jobscript(parse(run, cluster))
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "#SBATCH --ntasks=12\n" in text
    assert "#SBATCH --nodes=1\n" in text


def test_replicas_exceeding_the_node_are_refused(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp, cores=8, extra_run="replicas = [3, 1]\n")
    with pytest.raises(ValueError) as err:
        mfda_jobscript(parse(run, cluster))
    msg = str(err.value)
    # the message names every number that enters the count
    assert "12 tasks do not fit on one node of 'testcluster' (8 cores)" in msg
    assert "2 chain(s) x 6" in msg
    assert "N=64: 3 x 2 = 6" in msg and "N=32: 1 x 1 = 1" in msg
    assert "--chains" in msg and "--replicas" in msg
    assert "[lammps] cmd_multi_node" in msg
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()
    # without the replicas the same run fits (2 chains x 2 cores)
    run.write_text(run.read_text().replace("replicas = [3, 1]\n", ""))
    assert mfda_jobscript(parse(run, cluster)) == 0


def test_replicas_are_validated(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp, extra_run="replicas = [3]\n")
    with pytest.raises(ValueError, match="--replicas needs one value per level"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_invalid_run_settings(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    run.write_text(RUN_TOML.format(workdir="./w").replace("[64, 32]", "[32, 64]"))
    with pytest.raises(ValueError):
        mfda_jobscript(parse(run, cluster))


def test_likelihood_settings_are_validated(in_tmp: Path) -> None:
    # the job script only points to run.toml; the settings in it are checked here
    run, cluster = write_inputs(in_tmp)
    run.write_text(
        RUN_TOML.format(workdir="./w").replace("[0.0, 0.0]", "[0.0, 0.1, 0.2]")
    )
    with pytest.raises(
        ValueError, match="--likelihood-widths needs one value per level"
    ):
        mfda_jobscript(parse(run, cluster))
    run.write_text(
        RUN_TOML.format(workdir="./w").replace('fs_correction = "none"\n', "")
    )
    with pytest.raises(ValueError, match="--fs-correction is required"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_run_toml_lammps_cmd_wins(in_tmp: Path) -> None:
    run, cluster = write_inputs(
        in_tmp, extra_run='lammps_cmd = "mine {ncpu} {input}"\n'
    )
    mfda_jobscript(parse(run, cluster))
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "    --lammps-cmd" not in text  # the option line, not the comment


def test_requires_run_toml(in_tmp: Path) -> None:
    _, cluster = write_inputs(in_tmp)
    args = parse_args(
        parser(),
        [
            "-a",
            "mfda-jobscript",
            "--forward-model",
            "dummy",
            "--cluster-file",
            str(cluster),
        ],
    )
    with pytest.raises(ValueError, match="-c"):
        mfda_jobscript(args)


def test_cluster_options_exclusive(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp)
    with pytest.raises(ValueError, match="exactly one"):
        mfda_jobscript(parse(run, cluster, "--cluster", "marvin"))
    assert os.listdir(in_tmp).count("run-mfda-marvin.sh") == 0


# ------------------------------------------------------------- several nodes

MULTI_RUN_TOML = """\
forward_model = "md"
workdir = "./myrun"
chains = 12
molecules = [1024, 128, 32]
replicas = [3, 1, 1]
likelihood_widths = [0.0, 0.0, 0.0]
fs_correction = "none"
mcchainlength = 10
mcsubchainlength = 2
mcburnin = 2
"""


def levels(*replicas: int) -> list[tuple[int, int, int]]:
    """Return ``(N_k, M_k, cpus_k)`` for 1024/128/32 molecules (8/2/1 cores)."""
    return list(zip((1024, 128, 32), replicas, (8, 2, 1), strict=True))


def test_node_layout_one_node() -> None:
    # 12 chains x 8 cores = 96 cores
    assert node_layout(levels(1, 1, 1), 12, 96) == (1, 96)


def test_node_layout_ten_nodes() -> None:
    # 120 runs of 8 cores, 12 per node
    assert node_layout(levels(10, 10, 10), 12, 96) == (10, 96)


def test_node_layout_fewer_tasks_than_cores() -> None:
    # 2 chains x 3 replicas x 8 cores = 48 cores fit on one node of 96
    assert node_layout(levels(3, 1, 1), 2, 96) == (1, 48)
    # 4 runs of 8 cores on nodes of 12 cores: one run per node, 4 nodes of 8
    assert node_layout(levels(2, 1, 1), 2, 12) == (4, 8)


def test_node_layout_rounding() -> None:
    # 5 runs of 8 cores on nodes of 20 cores: only 2 runs fit on a node, so 2
    # nodes (40 cores >= 40) are not enough, 3 nodes are
    assert node_layout([(1024, 5, 8)], 1, 20) == (3, 16)
    # 3 runs of 3 cores on nodes of 8 cores: 2 runs per node on 2 nodes, and
    # 4 tasks per node would hold only one run, so tasks per node is 6
    assert node_layout([(1, 3, 3)], 1, 8) == (2, 6)


def test_node_layout_run_larger_than_node() -> None:
    with pytest.raises(ValueError, match="needs 8 cores"):
        node_layout(levels(1, 1, 1), 1, 4)


def multi_inputs(tmp: Path, extra: str = "", multi: bool = True) -> tuple[Path, Path]:
    """Write the 12-chain run TOML and a profile for the multi-node tests."""
    run, cluster = write_inputs(tmp, multi=multi)
    run.write_text(MULTI_RUN_TOML + extra)
    return run, cluster


def test_multi_node_header(in_tmp: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 12 chains, replicas 3/1/1: level 1 needs 36 runs of 8 cores, 12 per node
    run, cluster = multi_inputs(in_tmp)
    assert mfda_jobscript(parse(run, cluster)) == 0
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "#SBATCH --nodes=3\n#SBATCH --ntasks-per-node=96\n" in text
    assert "--ntasks=" not in text
    assert "--lammps-cmd 'srun -N1 -n {ncpu} lmp -i {input}'" in text
    out = capsys.readouterr().out
    assert "3 nodes x 96 tasks per node" in out and "Warning" not in out


def test_multi_node_without_profile_command(in_tmp: Path) -> None:
    run, cluster = multi_inputs(in_tmp, multi=False)
    with pytest.raises(ValueError, match=r"\[lammps\] cmd_multi_node"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_multi_node_warns_if_run_toml_sets_lammps_cmd(
    in_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, cluster = multi_inputs(in_tmp, extra='lammps_cmd = "mine {ncpu} {input}"\n')
    mfda_jobscript(parse(run, cluster))
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "    --lammps-cmd" not in text
    assert "#SBATCH --nodes=3\n" in text
    lines = capsys.readouterr().out.splitlines()
    assert any(ln.startswith("Warning:") and "single node" in ln for ln in lines)


def test_one_node_ignores_multi_node_command(in_tmp: Path) -> None:
    run, cluster = write_inputs(in_tmp, multi=True)
    mfda_jobscript(parse(run, cluster))
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "#SBATCH --nodes=1\n" in text and "#SBATCH --ntasks-per-node" not in text
    assert "--lammps-cmd 'srun -n {ncpu} lmp -i {input}'" in text


def test_marvin_multi_node_reference(in_tmp: Path) -> None:
    run = in_tmp / "run.toml"
    run.write_text(MULTI_RUN_TOML)
    out = in_tmp / "run.sh"
    args = parse_args(
        parser(),
        ["-a", "mfda-jobscript", "-c", str(run), "--cluster", "marvin"]
        + ["--jobscript", str(out)],
    )
    mfda_jobscript(args)
    reference = Path(__file__).parents[1] / "data" / "jobscript"
    expected = (reference / "jobscript_mfda_marvin_multinode.sh").read_text()
    assert out.read_text() == expected.replace("/abs/run.toml", str(run.resolve()))


def test_cmd_multi_node_is_validated(in_tmp: Path) -> None:
    _, cluster = write_inputs(in_tmp, multi=True)
    assert load_profile(cluster_file=cluster).lammps_cmd_multi_node == (
        "srun -N1 -n {ncpu} lmp -i {input}"
    )
    assert load_profile("marvin").lammps_cmd_multi_node.startswith("srun --exact -N1")
    cluster.write_text(
        PROFILE.format(cores=96, multi='cmd_multi_node = "srun -N1 lmp"\n')
    )
    with pytest.raises(ValueError, match="cmd_multi_node"):
        load_profile(cluster_file=cluster)
    # the key is optional
    cluster.write_text(PROFILE.format(cores=96, multi=""))
    assert load_profile(cluster_file=cluster).lammps_cmd_multi_node == ""


# ------------------------------------------------ the job command line is checked


def without_forward_model(run: Path) -> None:
    """Remove ``forward_model`` from the run TOML."""
    run.write_text(run.read_text().replace('forward_model = "md"\n', ""))


def test_forward_model_only_on_helper_command_line_is_refused(in_tmp: Path) -> None:
    """The job would exit 2 for the missing forward model, so no script is written."""
    run, cluster = write_inputs(in_tmp)
    without_forward_model(run)
    with pytest.raises(ValueError, match="needs --forward-model"):
        mfda_jobscript(parse(run, cluster, "--forward-model", "dummy"))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_algorithm_key_naming_the_helper_is_refused(in_tmp: Path) -> None:
    """``algorithm = "mfda-jobscript"`` in the run TOML contradicts ``-a markov-chain``."""
    run, cluster = write_inputs(in_tmp, extra_run='algorithm = "mfda-jobscript"\n')
    with pytest.raises(ValueError, match="contradicts"):
        mfda_jobscript(parse(run, cluster))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


@pytest.mark.parametrize(
    "option", [("--workdir", "cliwd"), ("--chains", "5"), ("--molecules", "64", "32")]
)
def test_run_option_only_on_helper_command_line_is_refused(
    in_tmp: Path, option: tuple[str, ...]
) -> None:
    """A run option that is not in the run TOML would not reach the job."""
    run, cluster = write_inputs(in_tmp)
    run.write_text(
        "\n".join(
            line
            for line in run.read_text().splitlines()
            if not line.startswith(option[0][2:].replace("-", "_"))
        )
    )
    with pytest.raises(ValueError, match=f"{option[0]}.*Put them into run.toml"):
        mfda_jobscript(parse(run, cluster, *option))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_lammps_cmd_only_on_helper_command_line_is_refused(in_tmp: Path) -> None:
    """The job passes the profile's command, so the helper option would be ignored."""
    run, cluster = write_inputs(in_tmp)
    with pytest.raises(ValueError, match="--lammps-cmd.*Put them into run.toml"):
        mfda_jobscript(parse(run, cluster, "--lammps-cmd", "mine {ncpu} {input}"))
    assert not (in_tmp / "run-mfda-testcluster.sh").exists()


def test_lammps_cmd_on_command_line_and_in_run_toml_is_not_an_error(
    in_tmp: Path,
) -> None:
    """The run TOML wins over the helper command line without an error."""
    run, cluster = write_inputs(
        in_tmp, extra_run='lammps_cmd = "mine {ncpu} {input}"\n'
    )
    mfda_jobscript(parse(run, cluster, "--lammps-cmd", "other {ncpu} {input}"))
    text = (in_tmp / "run-mfda-testcluster.sh").read_text()
    assert "    --lammps-cmd" not in text
