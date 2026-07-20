"""Auto-generated evaluation plots saved to reports/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)

from automl.core.constants import TASK_CLASSIFICATION
from automl.core.utils import ensure_dir


def generate_evaluation_plots(model, X: np.ndarray, y_true: pd.Series,
                              task: str, output_dir: str | Path,
                              prefix: str = "best") -> list[str]:
    out = ensure_dir(Path(output_dir) / "figures")
    artifacts: list[str] = []
    y_pred = model.predict(X)

    if task == TASK_CLASSIFICATION:
        # confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix")
        fig.tight_layout()
        p = out / f"{prefix}_confusion_matrix.png"
        fig.savefig(p, dpi=120); plt.close(fig); artifacts.append(str(p))

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            if proba.ndim == 2 and proba.shape[1] == 2:
                p1 = proba[:, 1]
                # ROC
                fpr, tpr, _ = roc_curve(y_true, p1)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(fpr, tpr, label="ROC"); ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC curve")
                fig.tight_layout()
                p = out / f"{prefix}_roc_curve.png"
                fig.savefig(p, dpi=120); plt.close(fig); artifacts.append(str(p))
                # PR
                prec, rec, _ = precision_recall_curve(y_true, p1)
                ap = average_precision_score(y_true, p1)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(rec, prec, label=f"AP={ap:.3f}")
                ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
                ax.set_title("Precision-Recall curve"); ax.legend()
                fig.tight_layout()
                p = out / f"{prefix}_pr_curve.png"
                fig.savefig(p, dpi=120); plt.close(fig); artifacts.append(str(p))
    else:
        residuals = np.asarray(y_true) - np.asarray(y_pred)
        # residual plot
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_pred, residuals, alpha=0.6, s=15)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Residual")
        ax.set_title("Residual plot")
        fig.tight_layout()
        p = out / f"{prefix}_residuals.png"
        fig.savefig(p, dpi=120); plt.close(fig); artifacts.append(str(p))
        # predicted vs actual
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(y_true, y_pred, alpha=0.6, s=15)
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "--", color="gray")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        ax.set_title("Predicted vs actual")
        fig.tight_layout()
        p = out / f"{prefix}_pred_vs_actual.png"
        fig.savefig(p, dpi=120); plt.close(fig); artifacts.append(str(p))

    return artifacts
