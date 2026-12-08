"""
Test the rule for ``-a`` on the command line against ``algorithm`` in the TOML file
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import pytest

from mfwater import argparser as argparser_module
from mfwater import parser
from mfwater.argparser import HELPER_ALGORITHMS, parse_args

p = parser()


def write_toml(tmp_path: Path, algorithm: str | None) -> str:
    """Write a run TOML file, optionally with an ``algorithm`` key.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory.
    algorithm : str | None
        Value of the ``algorithm`` key, or ``None`` to leave the key out.

    Returns
    -------
    str
        Path of the file.
    """
    lines = [
        "molecules = [32, 16]",
        "mcchainlength = 7",
        'forward-model = "dummy"',
    ]
    if algorithm is not None:
        lines.insert(0, f'algorithm = "{algorithm}"')
    f = tmp_path / "run.toml"
    f.write_text("\n".join(lines) + "\n")
    return str(f)


def test_algorithm_only_on_command_line(tmp_path: Path) -> None:
    """Without an algorithm key the command line decides"""
    cfg = write_toml(tmp_path, None)
    assert parse_args(p, ["-a", "markov-chain", "-c", cfg]).algorithm == "markov-chain"


def test_algorithm_only_in_toml(tmp_path: Path) -> None:
    """Without -a the TOML decides"""
    cfg = write_toml(tmp_path, "markov-chain")
    assert parse_args(p, ["-c", cfg]).algorithm == "markov-chain"


def test_algorithm_equal(tmp_path: Path) -> None:
    """The same algorithm in both places is fine"""
    cfg = write_toml(tmp_path, "markov-chain")
    assert parse_args(p, ["-a", "markov-chain", "-c", cfg]).algorithm == "markov-chain"


def test_algorithm_contradiction(tmp_path: Path) -> None:
    """Different algorithms are an error that names both and the file"""
    cfg = write_toml(tmp_path, "markov-chain")
    err = StringIO()
    with redirect_stdout(StringIO()), redirect_stderr(err):
        with pytest.raises(SystemExit):
            parse_args(p, ["-a", "mfmc-run", "-c", cfg])
    message = err.getvalue()
    assert "mfmc-run" in message
    assert "markov-chain" in message
    assert cfg in message


@pytest.mark.parametrize(
    ("helper", "run"),
    [
        ("mfda-jobscript", "markov-chain"),
        ("mfda-ncpu", "markov-chain"),
        ("mfmc-jobscript", "mfmc-run"),
    ],
)
def test_helper_with_run_toml(tmp_path: Path, helper: str, run: str) -> None:
    """A helper runs together with the TOML of its run, other keys still apply"""
    cfg = write_toml(tmp_path, run)
    args = parse_args(p, ["-a", helper, "-c", cfg, "--mcchainlength", "3"])
    assert args.algorithm == helper
    assert args.n_mc_chain_length == 7
    assert args.n_molecules == [32, 16]


@pytest.mark.parametrize(
    ("helper", "wrong_run"),
    [
        ("mfda-jobscript", "mfmc-run"),
        ("mfda-ncpu", "mfmc-run"),
        ("mfmc-jobscript", "markov-chain"),
        ("mfda-jobscript", "mfda-ncpu"),
    ],
)
def test_helper_with_wrong_run_toml(
    tmp_path: Path, helper: str, wrong_run: str
) -> None:
    """A helper with the TOML of another run is an error"""
    cfg = write_toml(tmp_path, wrong_run)
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        with pytest.raises(SystemExit):
            parse_args(p, ["-a", helper, "-c", cfg])


def test_smoke_is_not_a_helper(tmp_path: Path) -> None:
    """mfda-smoke writes into <workdir>/smoke of the run, so it gets no exception"""
    assert "mfda-smoke" not in HELPER_ALGORITHMS
    cfg = write_toml(tmp_path, "markov-chain")
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        with pytest.raises(SystemExit):
            parse_args(p, ["-a", "mfda-smoke", "-c", cfg])


def test_accident_jobscript_with_markov_chain_toml(tmp_path: Path) -> None:
    """The documented jobscript command must not turn into a markov-chain run"""
    cfg = write_toml(tmp_path, "markov-chain")
    args = parse_args(p, ["-a", "mfda-jobscript", "--cluster", "marvin", "-c", cfg])
    assert args.algorithm == "mfda-jobscript"


def test_no_algorithm_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither ``-a`` nor an ``algorithm`` key is a normal argparse error."""
    config = tmp_path / "run.toml"
    config.write_text("molecules = [100]\n")
    for argv in ([], ["-c", str(config)]):
        with pytest.raises(SystemExit) as exc:
            parse_args(parser(), argv)
        assert exc.value.code == 2
        assert "give -a or the 'algorithm' key" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_help_and_version_need_no_algorithm(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--help`` and ``--version`` exit with 0 before the algorithm is checked."""
    with pytest.raises(SystemExit) as exc:
        parse_args(parser(), [flag])
    assert exc.value.code == 0
