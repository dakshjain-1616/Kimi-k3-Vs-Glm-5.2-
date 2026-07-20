"""Evaluation visualizer for mlforge — confusion matrix, ROC, PR, residual plots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

from ..utils import ensure_dir, get_logger

logger = get_logger("evaluation.visualizer")

PathLike = Union[str, Path]


class Visualizer:
    """Generate evaluation plots and save them as PNGs to *report_dir*."""

    def __init__(self, report_dir: PathLike = "reports"):
        self.report_dir = Path(report_dir)
        ensure_dir(self.report_dir)

    # ------------------------------------------------------------------
    # Classification plots
    # ------------------------------------------------------------------
    def plot_confusion_matrix(self, y_true, y_pred, model_name: str = "model") -> Path:
        """Plot and save a confusion matrix heatmap."""
        try:
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, square=True)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"Confusion Matrix — {model_name}")
            fig.tight_layout()
            path = self.report_dir / f"confusion_matrix_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot confusion matrix: %s", exc)
            return Path()

    def plot_roc_curve(self, y_true, y_proba, model_name: str = "model") -> Path:
        """Plot and save an ROC curve (binary classification)."""
        try:
            y_proba = np.asarray(y_proba)
            if y_proba.ndim == 2:
                y_proba = y_proba[:, 1]
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            roc_auc = auc(fpr, tpr)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC={roc_auc:.3f})")
            ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC Curve — {model_name}")
            ax.legend(loc="lower right")
            fig.tight_layout()
            path = self.report_dir / f"roc_curve_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot ROC curve: %s", exc)
            return Path()

    def plot_pr_curve(self, y_true, y_proba, model_name: str = "model") -> Path:
        """Plot and save a precision-recall curve (binary classification)."""
        try:
            y_proba = np.asarray(y_proba)
            if y_proba.ndim == 2:
                y_proba = y_proba[:, 1]
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(recall, precision, color="green", lw=2)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"PR Curve — {model_name}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)
            fig.tight_layout()
            path = self.report_dir / f"pr_curve_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot PR curve: %s", exc)
            return Path()

    # ------------------------------------------------------------------
    # Regression plots
    # ------------------------------------------------------------------
    def plot_residuals(self, y_true, y_pred, model_name: str = "model") -> Path:
        """Plot and save a residual plot (regression)."""
        try:
            residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(y_pred, residuals, alpha=0.5, s=20, color="steelblue")
            ax.axhline(0, color="red", linestyle="--")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.set_title(f"Residual Plot — {model_name}")
            fig.tight_layout()
            path = self.report_dir / f"residuals_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot residuals: %s", exc)
            return Path()

    def plot_pred_vs_actual(self, y_true, y_pred, model_name: str = "model") -> Path:
        """Plot and save a prediction-vs-actual scatter (regression)."""
        try:
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(y_true, y_pred, alpha=0.5, s=20, color="coral")
            lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
            ax.plot(lims, lims, color="navy", linestyle="--", lw=1)
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title(f"Predicted vs Actual — {model_name}")
            fig.tight_layout()
            path = self.report_dir / f"pred_vs_actual_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot pred-vs-actual: %s", exc)
            return Path()


__all__ = ["Visualizer"]
