"""Shared pytest fixtures for mlforge tests."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Synthetic datasets
# ---------------------------------------------------------------------------


@pytest.fixture
def classification_data():
    """Small synthetic classification dataset with learnable signal."""
    rng = np.random.RandomState(42)
    n = 200
    age = rng.uniform(18, 70, n)
    income = rng.uniform(20000, 120000, n)
    score = rng.normal(50, 15, n)
    # Target depends on features so models can learn
    logit = 0.02 * (income - 70000) / 1000 + 0.03 * (score - 50) + 0.01 * (age - 40)
    prob = 1 / (1 + np.exp(-logit))
    target = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame({
        "age": age.round(1),
        "income": income.round(0),
        "city": rng.choice(["NYC", "LA", "Chicago", "Houston"], n),
        "is_member": rng.choice([True, False], n),
        "score": score.round(1),
        "target": target,
    })
    return df


@pytest.fixture
def regression_data():
    """Small synthetic regression dataset."""
    rng = np.random.RandomState(42)
    n = 100
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 10, n)
    y = 2 * x1 + 3 * x2 + rng.normal(0, 1, n)
    df = pd.DataFrame({
        "x1": x1.round(2),
        "x2": x2.round(2),
        "category": rng.choice(["A", "B", "C"], n),
        "flag": rng.choice([True, False], n),
        "target": y.round(2),
    })
    return df


# ---------------------------------------------------------------------------
# Config fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def classification_config():
    """Config dict for classification."""
    return {
        "seed": 42,
        "data": {
            "target": "target",
            "task": "classification",
            "test_size": 0.2,
        },
        "models": {"models": ["random_forest"]},
        "tuning": {"enabled": False, "cv_folds": 3},
        "evaluation": {"cv_folds": 3, "plots": False, "report_dir": "reports/test"},
        "tracking": {"enabled": False},
        "explainability": {"enabled": False},
        "persistence": {"enabled": False},
        "pipeline": {
            "validate": False,
            "eda": False,
            "clean": True,
            "engineer": True,
            "split": True,
            "tune": False,
            "evaluate": True,
            "explain": False,
            "persist": False,
            "track": False,
        },
    }


@pytest.fixture
def regression_config():
    """Config dict for regression."""
    return {
        "seed": 42,
        "data": {
            "target": "target",
            "task": "regression",
            "test_size": 0.2,
        },
        "models": {"models": ["random_forest"]},
        "tuning": {"enabled": False, "cv_folds": 3},
        "evaluation": {"cv_folds": 3, "plots": False, "report_dir": "reports/test"},
        "tracking": {"enabled": False},
        "explainability": {"enabled": False},
        "persistence": {"enabled": False},
        "pipeline": {
            "validate": False,
            "eda": False,
            "clean": True,
            "engineer": True,
            "split": True,
            "tune": False,
            "evaluate": True,
            "explain": False,
            "persist": False,
            "track": False,
        },
    }


# ---------------------------------------------------------------------------
# Temporary directories
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_model_dir(tmp_path):
    """Temporary model directory."""
    d = tmp_path / "models"
    d.mkdir()
    return str(d)


@pytest.fixture
def tmp_report_dir(tmp_path):
    """Temporary report directory."""
    d = tmp_path / "reports"
    d.mkdir()
    return str(d)


# ---------------------------------------------------------------------------
# FastAPI TestClient fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def api_client(tmp_path, classification_data):
    """FastAPI TestClient with a trained model in a temp directory."""
    from mlforge.config import from_dict
    from mlforge.pipeline import MLForgePipeline
    from mlforge.serving.app import app
    from fastapi.testclient import TestClient
    import os

    model_dir = tmp_path / "models"
    model_dir.mkdir()

    cfg_dict = {
        "seed": 42,
        "data": {"target": "target", "task": "classification", "test_size": 0.2},
        "models": {"models": ["random_forest"]},
        "tuning": {"enabled": False},
        "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
        "tracking": {"enabled": False},
        "explainability": {"enabled": False},
        "persistence": {"enabled": True, "model_dir": str(model_dir)},
        "pipeline": {
            "validate": False, "eda": False, "clean": True, "engineer": True,
            "split": True, "tune": False, "evaluate": True, "explain": False,
            "persist": True, "track": False,
        },
    }
    cfg = from_dict(cfg_dict)
    pipe = MLForgePipeline(cfg)
    pipe.run(df=classification_data)

    # Patch the serving app to use our temp model dir.
    from mlforge.serving import app as app_module
    from mlforge.serving.inference import InferenceService

    app_module.service = InferenceService(model_dir=str(model_dir))
    app_module.service.preload()

    with TestClient(app) as client:
        yield client
