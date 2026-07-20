"""Unit tests for evaluation metrics."""

import numpy as np
import pytest

from mlforge.evaluation.metrics import (
    classification_metrics,
    regression_metrics,
    compute_metrics,
)


class TestClassificationMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        m = classification_metrics(y_true, y_pred, y_proba=y_proba)
        assert m["accuracy"] == 1.0
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["roc_auc"] == 1.0

    def test_worst_predictions(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 0])
        m = classification_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0

    def test_2d_proba_handled(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
        m = classification_metrics(y_true, y_pred, y_proba=y_proba)
        assert "roc_auc" in m
        assert "pr_auc" in m


class TestRegressionMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])
        m = regression_metrics(y_true, y_pred)
        assert m["mae"] == 0.0
        assert m["rmse"] == 0.0
        assert m["r2"] == 1.0

    def test_constant_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.5, 2.5, 2.5, 2.5])
        m = regression_metrics(y_true, y_pred)
        assert m["mae"] > 0
        assert m["r2"] <= 0  # Worse than mean predictor


class TestComputeMetrics:
    def test_classification_dispatch(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        m = compute_metrics(y_true, y_pred, "classification")
        assert m["accuracy"] == 1.0

    def test_regression_dispatch(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(y_true, y_pred, "regression")
        assert m["r2"] == 1.0
