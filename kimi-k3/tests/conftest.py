"""Shared fixtures: synthetic datasets and configs (fast, deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from automl.core.config import AutoMLConfig


@pytest.fixture()
def clf_df() -> pd.DataFrame:
    rng = np.random.RandomState(42)
    n = 200
    a = rng.randn(n)
    b = rng.choice(["x", "y", "z"], n)
    c = rng.randn(n)
    y = ((a + (b == "x") + 0.5 * c) > 0.5).astype(int)
    return pd.DataFrame({"num_a": a, "cat_b": b, "num_c": c, "target": y})


@pytest.fixture()
def reg_df() -> pd.DataFrame:
    rng = np.random.RandomState(42)
    n = 200
    a = rng.randn(n)
    b = rng.choice(["x", "y"], n)
    y = 3 * a + (b == "x") * 2 + rng.randn(n) * 0.1
    return pd.DataFrame({"num_a": a, "cat_b": b, "target": y})


def make_config(path: str, target: str, task: str, tmp_path,
                models=("logistic_regression", "random_forest"),
                n_trials: int = 2) -> AutoMLConfig:
    return AutoMLConfig(
        random_seed=42,
        data={"path": path, "target_column": target, "task": task,
              "test_size": 0.2, "val_size": 0.2},
        tuning={"enabled": True, "n_trials": n_trials, "cv_folds": 3},
        training={"models": list(models), "cv_folds": 3},
        explainability={"enabled": True, "shap_sample_size": 100,
                        "permutation_repeats": 3},
        tracking={"enabled": True,
                  "tracking_uri": f"sqlite:///{tmp_path}/mlflow_test.db",
                  "experiment_name": "pytest"},
        output={"models_dir": str(tmp_path / "models"),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs")},
    )


@pytest.fixture()
def clf_config(clf_df, tmp_path) -> AutoMLConfig:
    csv = tmp_path / "clf.csv"
    clf_df.to_csv(csv, index=False)
    return make_config(str(csv), "target", "classification", tmp_path)


@pytest.fixture()
def reg_config(reg_df, tmp_path) -> AutoMLConfig:
    csv = tmp_path / "reg.csv"
    reg_df.to_csv(csv, index=False)
    return make_config(str(csv), "target", "regression", tmp_path,
                       models=("linear_regression", "random_forest"))
