"""CLI tests via Click's CliRunner."""

import os

import pandas as pd
from click.testing import CliRunner

from automl.cli.main import app


def test_help_lists_all_commands():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ["train", "evaluate", "predict", "compare", "explain",
                "benchmark", "serve", "clean", "validate"]:
        assert cmd in result.output


def test_validate_command(clf_config, tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    clf_config.to_yaml(cfg_path)
    result = CliRunner().invoke(app, ["validate", "--config", str(cfg_path)])
    assert result.exit_code == 0, result.output
    assert '"passed": true' in result.output


def test_train_then_predict_and_evaluate(clf_config, tmp_path):
    runner = CliRunner()
    cfg_path = tmp_path / "cfg.yaml"
    clf_config.to_yaml(cfg_path)

    r = runner.invoke(app, ["train", "--config", str(cfg_path)])
    assert r.exit_code == 0, r.output
    model = tmp_path / "models" / "best_model.joblib"
    assert model.exists()

    out_csv = tmp_path / "preds.csv"
    r = runner.invoke(app, ["predict", "--model", str(model),
                            "--input", clf_config.data.path,
                            "--output", str(out_csv)])
    assert r.exit_code == 0, r.output
    preds = pd.read_csv(out_csv)
    assert "prediction" in preds.columns

    r = runner.invoke(app, ["evaluate", "--model", str(model),
                            "--data", clf_config.data.path])
    assert r.exit_code == 0, r.output
    assert '"roc_auc"' in r.output

    r = runner.invoke(app, ["explain", "--model", str(model),
                            "--data", clf_config.data.path])
    assert r.exit_code == 0, r.output
