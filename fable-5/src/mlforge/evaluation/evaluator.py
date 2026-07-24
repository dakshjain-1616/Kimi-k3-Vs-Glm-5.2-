"""Evaluator: computes metrics and auto-generates evaluation plots.

Classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
confusion matrix (+ ROC / PR-curve / confusion-matrix plots).
Regression: MAE, RMSE, R2 (+ residual and predicted-vs-actual plots).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from mlforge.core.logging import get_logger

logger = get_logger("evaluation.evaluator")


def compute_metrics(
    task_type: str,
    y_true,
    y_pred,
    y_proba: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute the standard metric set for a task type.

    ``y_proba`` (classification only): probability matrix of shape
    (n_samples, n_classes) from ``predict_proba``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if task_type == "classification":
        n_classes = len(np.unique(y_true))
        binary = n_classes == 2
        avg = "binary" if binary else "weighted"
        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        if y_proba is not None:
            try:
                if binary:
                    pos = y_proba[:, 1]
                    metrics["roc_auc"] = float(roc_auc_score(y_true, pos))
                    metrics["pr_auc"] = float(average_precision_score(y_true, pos))
                else:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                    )
            except Exception as exc:  # pragma: no cover - degenerate label sets
                logger.warning("Could not compute AUC metrics: %s", exc)
        return metrics

    # regression
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


class Evaluator:
    """Evaluate a fitted pipeline on held-out data and generate reports."""

    def __init__(self, task_type: str, output_dir: str | Path) -> None:
        self.task_type = task_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def evaluate(self, pipeline, X_test, y_test, make_plots: bool = True) -> dict[str, Any]:
        y_pred = pipeline.predict(X_test)
        y_proba = None
        if self.task_type == "classification" and hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X_test)
            except Exception as exc:  # pragma: no cover
                logger.warning("predict_proba failed: %s", exc)

        metrics = compute_metrics(self.task_type, y_test, y_pred, y_proba)
        metrics_path = self.output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        logger.info("Saved metrics to %s: %s", metrics_path,
                    {k: v for k, v in metrics.items() if not isinstance(v, list)})

        if make_plots:
            if self.task_type == "classification":
                self._classification_plots(np.asarray(y_test), np.asarray(y_pred), y_proba)
            else:
                self._regression_plots(np.asarray(y_test), np.asarray(y_pred))
        return metrics

    # ------------------------------------------------------------------
    def _classification_plots(self, y_true, y_pred, y_proba) -> None:
        # Confusion matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred)).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title("Confusion Matrix")
        self._save(fig, "confusion_matrix.png")

        if y_proba is None or len(np.unique(y_true)) != 2:
            return
        pos = y_proba[:, 1]

        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, pos)
        auc = roc_auc_score(y_true, pos)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        self._save(fig, "roc_curve.png")

        # PR curve
        prec, rec, _ = precision_recall_curve(y_true, pos)
        ap = average_precision_score(y_true, pos)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec, prec, label=f"PR (AP={ap:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve")
        ax.legend()
        self._save(fig, "pr_curve.png")

    # ------------------------------------------------------------------
    def _regression_plots(self, y_true, y_pred) -> None:
        residuals = y_true - y_pred

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_pred, residuals, s=8, alpha=0.4)
        ax.axhline(0, color="red", linestyle="--", alpha=0.6)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual")
        ax.set_title("Residuals vs Predicted")
        self._save(fig, "residuals.png")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_true, y_pred, s=8, alpha=0.4)
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", alpha=0.6)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Predicted vs Actual")
        self._save(fig, "predicted_vs_actual.png")

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist(residuals, bins=40, alpha=0.8)
        ax.set_xlabel("Residual")
        ax.set_ylabel("Count")
        ax.set_title("Residual Distribution")
        self._save(fig, "residual_hist.png")

    # ------------------------------------------------------------------
    def _save(self, fig, name: str) -> None:
        path = self.output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)
        logger.info("Saved plot %s", path)
