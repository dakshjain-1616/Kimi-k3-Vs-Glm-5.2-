"""Unit tests for model registry, tuning, CV, and metrics."""

import numpy as np
import pandas as pd
import pytest

from automl.core.config import TuningConfig
from automl.cross_validation.cv import cross_validate_model
from automl.evaluation.evaluator import compute_metrics
from automl.models.registry import MODEL_REGISTRY, get_applicable_models
from automl.tuning.optuna_tuner import tune_model


def test_registry_has_all_models():
    expected = {"logistic_regression", "linear_regression", "random_forest",
                "extra_trees", "gradient_boosting", "xgboost", "lightgbm",
                "catboost", "svm"}
    assert expected == set(MODEL_REGISTRY)


def test_applicable_models_by_task():
    clf = get_applicable_models("classification")
    reg = get_applicable_models("regression")
    assert "logistic_regression" in clf and "logistic_regression" not in reg
    assert "linear_regression" in reg and "linear_regression" not in clf
    assert "random_forest" in clf and "random_forest" in reg


def test_all_models_build_both_tasks():
    for name, w in get_applicable_models("classification").items():
        w.build(seed=1, task="classification")
    for name, w in get_applicable_models("regression").items():
        w.build(seed=1, task="regression")


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        get_applicable_models("classification", ["not_a_model"])


def test_wrong_task_model_raises():
    with pytest.raises(KeyError):
        get_applicable_models("classification", ["linear_regression"])


@pytest.fixture()
def clf_arrays():
    rng = np.random.RandomState(0)
    X = rng.randn(150, 4)
    y = pd.Series((X[:, 0] + X[:, 1] > 0).astype(int))
    return X, y


def test_tuner_respects_budget(clf_arrays):
    X, y = clf_arrays
    w = get_applicable_models("classification")["random_forest"]
    cfg = TuningConfig(enabled=True, n_trials=3, cv_folds=3)
    res = tune_model(w, X, y, "classification", cfg, seed=42)
    assert res["n_trials"] <= 3
    assert 0.0 <= res["best_score"] <= 1.0
    assert isinstance(res["best_params"], dict) and res["best_params"]


def test_cv_reproducible(clf_arrays):
    X, y = clf_arrays
    w = get_applicable_models("classification")["random_forest"]
    r1 = cross_validate_model(w.build(seed=42, task="classification"), X, y,
                              "classification", folds=3, seed=42)
    r2 = cross_validate_model(w.build(seed=42, task="classification"), X, y,
                              "classification", folds=3, seed=42)
    assert r1["fold_scores"] == r2["fold_scores"]
    assert len(r1["fold_scores"]) == 3


def test_classification_metrics_complete(clf_arrays):
    X, y = clf_arrays
    w = get_applicable_models("classification")["random_forest"]
    est = w.build(seed=42, task="classification").fit(X[:120], y[:120])
    m = compute_metrics(est, X[120:], y[120:], "classification")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        assert k in m and 0.0 <= m[k] <= 1.0
    assert "confusion_matrix" in m


def test_regression_metrics_complete():
    rng = np.random.RandomState(0)
    X = rng.randn(150, 3)
    y = pd.Series(X[:, 0] * 2 + rng.randn(150) * 0.1)
    w = get_applicable_models("regression")["random_forest"]
    est = w.build(seed=42, task="regression").fit(X[:120], y[:120])
    m = compute_metrics(est, X[120:], y[120:], "regression")
    assert {"mae", "rmse", "r2"} <= set(m)
    assert m["r2"] > 0.5  # beats mean baseline on learnable signal
