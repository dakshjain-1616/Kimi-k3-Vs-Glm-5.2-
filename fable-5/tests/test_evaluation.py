"""Unit tests: metric computation sanity (known-correct / known-wrong)."""

import numpy as np
import pytest

from mlforge.evaluation import compute_metrics


def test_perfect_classification_scores_one():
    y = np.array([0, 1, 0, 1])
    proba = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
    m = compute_metrics("classification", y, y, proba)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0


def test_all_wrong_classification_scores_zero():
    y_true = np.array([0, 1, 0, 1])
    y_pred = 1 - y_true
    m = compute_metrics("classification", y_true, y_pred)
    assert m["accuracy"] == 0.0
    assert m["f1"] == 0.0


def test_confusion_matrix_shape():
    y = np.array([0, 1, 1, 0, 1])
    m = compute_metrics("classification", y, y)
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (2, 2)
    assert cm.sum() == 5


def test_regression_metrics_perfect_and_offset():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    perfect = compute_metrics("regression", y, y)
    assert perfect["r2"] == 1.0
    assert perfect["mae"] == 0.0
    off = compute_metrics("regression", y, y + 1.0)
    assert off["mae"] == pytest.approx(1.0)
    assert off["rmse"] == pytest.approx(1.0)
    assert off["r2"] < 1.0
