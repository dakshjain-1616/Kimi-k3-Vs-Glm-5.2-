"""Metric computation for classification and regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)

from automl.core.constants import (CLASSIFICATION_METRICS,
                                   REGRESSION_METRICS, TASK_CLASSIFICATION)


def _positive_proba(model, X) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X)
    if proba.ndim == 2 and proba.shape[1] == 2:
        return proba[:, 1]
    return None  # multiclass: ROC/PR AUC omitted


def compute_metrics(model, X: np.ndarray, y_true: pd.Series, task: str,
                    metrics: list[str] | None = None) -> dict:
    """Compute the requested (or default full) metric set."""
    y_pred = model.predict(X)
    out: dict = {}

    if task == TASK_CLASSIFICATION:
        wanted = metrics or CLASSIFICATION_METRICS
        proba = _positive_proba(model, X)
        avg = "binary" if y_true.nunique() == 2 else "weighted"
        if "accuracy" in wanted:
            out["accuracy"] = float(accuracy_score(y_true, y_pred))
        if "precision" in wanted:
            out["precision"] = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
        if "recall" in wanted:
            out["recall"] = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
        if "f1" in wanted:
            out["f1"] = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
        if proba is not None and "roc_auc" in wanted:
            out["roc_auc"] = float(roc_auc_score(y_true, proba))
        if proba is not None and "pr_auc" in wanted:
            out["pr_auc"] = float(average_precision_score(y_true, proba))
        out["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    else:
        wanted = metrics or REGRESSION_METRICS
        if "mae" in wanted:
            out["mae"] = float(mean_absolute_error(y_true, y_pred))
        if "rmse" in wanted:
            out["rmse"] = float(mean_squared_error(y_true, y_pred) ** 0.5)
        if "r2" in wanted:
            out["r2"] = float(r2_score(y_true, y_pred))
        out["residuals"] = (np.asarray(y_true) - np.asarray(y_pred)).tolist()

    return out
