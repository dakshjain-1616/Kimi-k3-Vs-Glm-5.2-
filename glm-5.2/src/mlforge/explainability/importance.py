"""Feature importance for mlforge — feature_importances_ + permutation importance."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance

from ..utils import ensure_dir, get_logger

logger = get_logger("explainability.importance")

PathLike = Union[str, Path]


class FeatureImportance:
    """Extract and visualize feature importance.

    Combines native ``feature_importances_`` (or ``coef_``) with permutation
    importance for a model-agnostic view.
    """

    def __init__(self, report_dir: PathLike = "reports", max_display: int = 20):
        self.report_dir = Path(report_dir)
        ensure_dir(self.report_dir)
        self.max_display = max_display

    # ------------------------------------------------------------------
    def native_importance(self, model, feature_names: Optional[List[str]] = None) -> Dict[str, float]:
        """Return native feature importances (feature_importances_ or coef_)."""
        from ..models.base import ModelWrapper
        estimator = model.estimator if isinstance(model, ModelWrapper) else model
        fi = getattr(estimator, "feature_importances_", None)
        if fi is None:
            coef = getattr(estimator, "coef_", None)
            if coef is not None:
                coef = np.asarray(coef)
                if coef.ndim == 1:
                    fi = np.abs(coef)
                else:
                    fi = np.abs(coef).mean(axis=0)
        if fi is None:
            logger.info("Model has no native feature importances.")
            return {}
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(fi))]
        return {name: float(val) for name, val in zip(feature_names, fi)}

    def permutation_importance(
        self,
        model,
        X,
        y,
        scoring: Optional[str] = None,
        n_repeats: int = 5,
        random_state: int = 42,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Compute permutation importance and return a dict of feature → score."""
        from ..models.base import ModelWrapper
        estimator = model.estimator if isinstance(model, ModelWrapper) else model
        try:
            result = permutation_importance(
                estimator, X, y, scoring=scoring, n_repeats=n_repeats,
                random_state=random_state, n_jobs=-1,
            )
        except Exception as exc:
            logger.warning("Permutation importance failed: %s", exc)
            return {}
        if feature_names is None:
            if hasattr(X, "columns"):
                feature_names = list(X.columns)
            else:
                feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        return {name: float(val) for name, val in zip(feature_names, result.importances_mean)}

    # ------------------------------------------------------------------
    def plot_importance(
        self,
        importances: Dict[str, float],
        model_name: str = "model",
        title: str = "Feature Importance",
        filename: str = "feature_importance",
    ) -> Path:
        """Plot a horizontal bar chart of *importances* and save to PNG."""
        if not importances:
            logger.warning("No importances to plot.")
            return Path()
        try:
            items = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)[: self.max_display]
            names = [k for k, _ in items][::-1]
            values = [v for _, v in items][::-1]
            fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.35)))
            ax.barh(names, values, color="steelblue")
            ax.set_xlabel("Importance")
            ax.set_title(f"{title} — {model_name}")
            fig.tight_layout()
            path = self.report_dir / f"{filename}_{model_name}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            return path
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot importance: %s", exc)
            plt.close("all")
            return Path()

    def explain(
        self,
        model,
        X,
        y,
        model_name: str = "model",
        feature_names: Optional[List[str]] = None,
        scoring: Optional[str] = None,
    ) -> dict:
        """Compute both native + permutation importance and plot them.

        Returns a dict with ``native``, ``permutation``, and ``plots``.
        """
        if feature_names is None and hasattr(X, "columns"):
            feature_names = list(X.columns)

        native = self.native_importance(model, feature_names)
        perm = self.permutation_importance(model, X, y, scoring=scoring, feature_names=feature_names)

        plots: dict = {}
        if native:
            plots["native"] = str(self.plot_importance(native, model_name, "Native Feature Importance", "feature_importance"))
        if perm:
            plots["permutation"] = str(self.plot_importance(perm, model_name, "Permutation Importance", "permutation_importance"))

        return {"native": native, "permutation": perm, "plots": plots}


__all__ = ["FeatureImportance"]
