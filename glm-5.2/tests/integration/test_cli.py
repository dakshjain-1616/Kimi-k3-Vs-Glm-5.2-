"""Integration test: CLI commands via Click's CliRunner."""

import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from mlforge.cli import cli


@pytest.fixture
def titanic_config(tmp_path):
    """Create a minimal config pointing to the titanic dataset."""
    cfg = f"""
seed: 42
data:
  target: survived
  task: classification
  test_size: 0.2
  path: datasets/titanic.csv
models:
  models:
    - random_forest
tuning:
  enabled: false
  cv_folds: 3
evaluation:
  cv_folds: 3
  plots: false
  report_dir: {tmp_path / "reports"}
tracking:
  enabled: false
explainability:
  enabled: false
persistence:
  enabled: true
  model_dir: {tmp_path / "models"}
pipeline:
  validate: false
  eda: false
  clean: true
  engineer: true
  split: true
  tune: false
  evaluate: true
  explain: false
  persist: true
  track: false
"""
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(cfg)
    return str(cfg_path), str(tmp_path / "models")


class TestCLI:
    def test_train_command(self, titanic_config):
        cfg_path, model_dir = titanic_config
        runner = CliRunner()
        result = runner.invoke(cli, ["train", "--config", cfg_path])
        assert result.exit_code == 0, f"train failed: {result.output}\n{result.exception}"

    def test_validate_command(self, titanic_config):
        cfg_path, _ = titanic_config
        runner = CliRunner()
        result = runner.invoke(cli, ["validate", "--config", cfg_path])
        assert result.exit_code == 0, f"validate failed: {result.output}"

    def test_clean_command(self):
        """Clean command uses --all flag to remove artifacts."""
        runner = CliRunner()
        result = runner.invoke(cli, ["clean", "--all"])
        assert result.exit_code == 0, f"clean failed: {result.output}"

    def test_help_command(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "train" in result.output
        assert "predict" in result.output
        assert "serve" in result.output
