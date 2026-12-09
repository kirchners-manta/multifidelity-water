"""
Test that ``--forward-model`` has no default and that ``--workdir`` defaults per algorithm
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mfwater import parser
from mfwater.algo_mfmc_run.config import build_config
from mfwater.argparser import parse_args

p = parser()

#: algorithms that read ``args.forward_model``
NEED_FORWARD_MODEL = [
    "markov-chain",
    "mfmc-run",
    "mfda-smoke",
    "mfda-jobscript",
    "mfmc-jobscript",
]
#: algorithms that never read it
NO_FORWARD_MODEL = [
    "build",
    "chemmodel-prep",
    "chemmodel-post",
    "mfmc-prep",
    "model-select",
    "eval-estimator",
    "mfmc",
    "mfda-ncpu",
]


@pytest.mark.parametrize("algorithm", NEED_FORWARD_MODEL)
def test_missing_forward_model_is_an_error(
    algorithm: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The error names the option and both choices"""
    with pytest.raises(SystemExit) as exc:
        parse_args(p, ["-a", algorithm])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--forward-model" in err
    assert "dummy" in err
    assert "md" in err


@pytest.mark.parametrize("algorithm", NEED_FORWARD_MODEL)
@pytest.mark.parametrize("model", ["dummy", "md"])
def test_forward_model_given_on_command_line(algorithm: str, model: str) -> None:
    """With the option the value is resolved as given"""
    args = parse_args(p, ["-a", algorithm, "--forward-model", model])
    assert args.forward_model == model


def test_forward_model_given_in_toml(tmp_path: Path) -> None:
    """The run TOML supplies the option too"""
    toml = tmp_path / "run.toml"
    toml.write_text('algorithm = "mfmc-run"\nforward-model = "dummy"\n')
    assert parse_args(p, ["-c", str(toml)]).forward_model == "dummy"


def test_missing_forward_model_in_toml_is_an_error(tmp_path: Path) -> None:
    """A TOML without the key gives the same error"""
    toml = tmp_path / "run.toml"
    toml.write_text('algorithm = "markov-chain"\n')
    with pytest.raises(SystemExit):
        parse_args(p, ["-c", str(toml)])


@pytest.mark.parametrize("algorithm", NO_FORWARD_MODEL)
def test_forward_model_not_needed(algorithm: str) -> None:
    """Algorithms that do not use the option parse without it"""
    assert parse_args(p, ["-a", algorithm]).forward_model is None


def test_workdir_default_markov_chain() -> None:
    """markov-chain and its helpers keep ./mfda_run"""
    for algorithm in ("markov-chain", "mfda-smoke", "mfda-jobscript", "mfda-ncpu"):
        args = parse_args(p, ["-a", algorithm, "--forward-model", "dummy"])
        assert args.workdir == "./mfda_run"


def test_workdir_default_mfmc_run() -> None:
    """mfmc-run and its job script command use the current directory"""
    for algorithm in ("mfmc-run", "mfmc-jobscript"):
        args = parse_args(p, ["-a", algorithm, "--forward-model", "dummy"])
        assert args.workdir == "."


def test_workdir_explicit_value_is_kept() -> None:
    """An explicit --workdir is not changed by the default"""
    argv = ["-a", "mfmc-run", "--forward-model", "dummy", "--workdir", "./x"]
    assert parse_args(p, argv).workdir == "./x"


def test_mfmc_run_config_resolves_workdir() -> None:
    """The settings of mfmc-run get the current directory as work directory"""
    argv = [
        "-a",
        "mfmc-run",
        "--forward-model",
        "dummy",
        "--molecules",
        "64",
        "32",
        "--evals",
        "3",
        "--budgets",
        "6",
        "20",
    ]
    cfg = build_config(parse_args(p, argv))
    assert cfg.workdir == Path(".")
    assert cfg.forward_model == "dummy"
