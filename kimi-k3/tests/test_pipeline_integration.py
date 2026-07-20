"""Integration tests: full pipeline on small synthetic data."""

import json
from pathlib import Path

import pandas as pd
import pytest

from automl.core.pipeline import run_pipeline
from automl.inference.predictor import Predictor


def test_full_pipeline_classification(clf_config):
    ctx = run_pipeline(clf_config)
    assert ctx.comparison["best_model_name"] is not None
    m = ctx.test_metrics
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert k in m and 0.0 <= m[k] <= 1.0
    # learnable signal -> must beat majority baseline
    assert m["roc_auc"] > 0.7
    assert Path(ctx.model_path).exists()

    # artifacts
    reports = Path(clf_config.output.reports_dir)
    assert (reports / "leaderboard.csv").exists()
    assert (reports / "evaluation_report.json").exists()
    assert (reports / "validation_report.json").exists()
    assert (reports / "eda" / "summary_statistics.csv").exists()
    assert (reports / "explanations" / "explanation_report.md").exists()

    # predictor round-trip on raw rows
    df = pd.read_csv(clf_config.data.path)
    p = Predictor.load(ctx.model_path)
    out = p.predict_frame(df.drop(columns=["target"]).head(5))
    assert len(out) == 5
    assert set(out["prediction"]).issubset({0, 1})


def test_full_pipeline_regression(reg_config):
    ctx = run_pipeline(reg_config)
    m = ctx.test_metrics
    assert {"mae", "rmse", "r2"} <= set(m)
    assert m["r2"] > 0.5  # beats mean baseline on learnable signal
    reports = Path(reg_config.output.reports_dir)
    figs = list((reports / "figures").glob("*.png"))
    assert any("residuals" in f.name for f in figs)


def test_pipeline_deterministic(clf_config, tmp_path):
    ctx1 = run_pipeline(clf_config)
    cfg2 = clf_config.model_copy(deep=True)
    cfg2.output.models_dir = str(tmp_path / "m2")
    cfg2.output.reports_dir = str(tmp_path / "r2")
    cfg2.tracking.experiment_name = "pytest2"
    ctx2 = run_pipeline(cfg2)
    assert ctx1.comparison["best_model_name"] == ctx2.comparison["best_model_name"]
    for k, v in ctx1.test_metrics.items():
        if isinstance(v, float):
            assert v == pytest.approx(ctx2.test_metrics[k])


def test_pipeline_leakage_column_dropped(tmp_path):
    # categorical column bijective with target must be dropped
    df = pd.DataFrame({
        "x": [float(i) for i in range(100)],
        "leak": ["a" if i % 2 else "b" for i in range(100)],
        "target": [i % 2 for i in range(100)],
    })
    csv = tmp_path / "leak.csv"
    df.to_csv(csv, index=False)
    from tests.conftest import make_config
    cfg = make_config(str(csv), "target", "classification", tmp_path, n_trials=1)
    ctx = run_pipeline(cfg, stages=["load", "detect", "validate", "clean"])
    assert "leak" in ctx.metadata.dropped_columns
