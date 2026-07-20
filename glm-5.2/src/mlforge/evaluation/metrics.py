"""Evaluation metrics for mlforge — classification and regression."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from ..utils import get_logger

logger = get_logger("evaluation.metrics")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true,
    y_pred,
    y_proba: Optional[np.ndarray] = None,
    average: str = "binary",
) -> Dict[str, float]:
    """Compute the full classification metric suite.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_proba : np.ndarray, optional
        Predicted probabilities for the positive class (shape [n_samples] or
        [n_samples, n_classes]). Required for ROC-AUC and PR-AUC.
    average : str
        Averaging for multi-class metrics (``binary|macro|micro|weighted``).

    Returns
    -------
    dict
        accuracy, precision, recall, f1, roc_auc, pr_auc.
    """
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }

    if y_proba is not None:
        y_proba_arr = np.asarray(y_proba)
        # For binary classification with 2D probabilities, use positive class column.
        if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == 2:
            y_proba_bin = y_proba_arr[:, 1]
        else:
            y_proba_bin = y_proba_arr
        try:
            if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] > 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba_arr, multi_class="ovr"))
            else:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba_bin))
        except Exception as exc:
            logger.debug("Could not compute ROC-AUC: %s", exc)
            metrics["roc_auc"] = float("nan")
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_proba_bin))
        except Exception as exc:
            logger.debug("Could not compute PR-AUC: %s", exc)
            metrics["pr_auc"] = float("nan")
    return metrics


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Compute the full regression metric suite.

    Returns
    -------
    dict
        mae, rmse, r2, mape.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE — guard against division by zero.
    mask = np.abs(y_true) > 1e-9
    if mask.sum() > 0:
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    else:
        mape = float("nan")

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def compute_metrics(y_true, y_pred, task: str, y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Dispatch to classification or regression metrics by *task*."""
    if task == "classification":
        return classification_metrics(y_true, y_pred, y_proba)
    return regression_metrics(y_true, y_pred)


__all__ = ["classification_metrics", "regression_metrics", "compute_metrics"]
