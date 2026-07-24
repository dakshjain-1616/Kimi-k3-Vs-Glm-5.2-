"""CLI tests via Typer's CliRunner."""

import yaml
from typer.testing import CliRunner

from mlforge.cli import app

runner = CliRunner()

ALL_COMMANDS = [
    "train",
    "evaluate",
    "predict",
    "compare",
    "explain",
    "benchmark",
    "serve",
    "clean",
    "validate",
]


def test_help_lists_all_nine_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ALL_COMMANDS:
        assert cmd in result.output


def test_validate_command_on_synthetic_config(tmp_path, synthetic_classification_df):
    csv = tmp_path / "d.csv"
    synthetic_classification_df.to_csv(csv, index=False)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "cli_test",
                "dataset": {"name": "d", "source": str(csv), "target": "target"},
            }
        )
    )
    result = runner.invoke(app, ["validate", "--config", str(cfg_path)])
    assert result.exit_code == 0
    assert "PASSED" in result.output


def test_validate_command_bad_config(tmp_path):
    p = tmp_path / "broken.yaml"
    p.write_text("this is: [not, a, valid, mlforge, config")
    result = runner.invoke(app, ["validate", "--config", str(p)])
    assert result.exit_code != 0
