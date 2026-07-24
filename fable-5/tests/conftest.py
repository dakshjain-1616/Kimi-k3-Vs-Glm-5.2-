"""Shared fixtures for the MLForge test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlforge.core.config import MLForgeConfig


@pytest.fixture(scope="session")
def synthetic_classification_df() -> pd.DataFrame:
    """Small synthetic binary-classification dataset with mixed dtypes."""
    rng = np.random.RandomState(0)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.uniform(0, 10, size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    flag = rng.choice([True, False], size=n)
    logit = 1.6 * x1 - 0.4 * x2 + (cat == "a") * 1.2 + flag * 0.8
    y = (logit + rng.normal(scale=0.5, size=n) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "flag": flag, "target": y})
    df.loc[df.sample(12, random_state=1).index, "x1"] = np.nan  # some missing values
    return df


@pytest.fixture(scope="session")
def synthetic_regression_df() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    n = 240
    x1 = rng.normal(size=n)
    x2 = rng.uniform(0, 5, size=n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture()
def clf_config(tmp_path, synthetic_classification_df) -> MLForgeConfig:
    """Config pointing at a synthetic CSV, tiny HPO budget, tracking off."""
    csv = tmp_path / "synth.csv"
    synthetic_classification_df.to_csv(csv, index=False)
    return MLForgeConfig.model_validate(
        {
            "experiment_name": "synth_clf",
            "seed": 7,
            "dataset": {
                "name": "synth",
                "source": str(csv),
                "target": "target",
                "task_type": "classification",
            },
            "hpo": {"enabled": True, "n_trials": 1, "cv_folds": 2},
            "models": {"include": ["logistic_regression", "random_forest"]},
            "tracking": {"enabled": False},
            "output": {
                "models_dir": str(tmp_path / "models"),
                "reports_dir": str(tmp_path / "reports"),
                "logs_dir": str(tmp_path / "logs"),
            },
        }
    )
