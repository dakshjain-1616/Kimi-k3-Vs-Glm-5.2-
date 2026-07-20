"""SHAP explainer for mlforge — auto-selects Tree/Linear/Kernel explainer.

Automatically picks the appropriate SHAP explainer based on the underlying
model type, computes SHAP values, and generates summary/beeswarm/waterfall
plots. Falls back gracefully when an explainer is incompatible.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..utils import ensure_dir, get_logger

logger = get_logger("explainability.shap")

PathLike = Union[str, Path]

# Model class names that SHAP's TreeExplainer supports.
_TREE_MODELS = {
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "XGBClassifier", "XGBRegressor",
    "LGBMClassifier", "LGBMRegressor",
    "CatBoostClassifier", "CatBoostRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor",
}

# Models with a linear decision boundary (LinearExplainer).
_LINEAR_MODELS = {
    "LogisticRegression", "LinearRegression", "Ridge", "Lasso",
    "ElasticNet", "SGDClassifier", "SGDRegressor",
    "SVC", "SVR",
}


class SHAPExplainer:
    """Compute SHAP values and generate plots with automatic explainer selection.

    Parameters
    ----------
    report_dir : path-like
        Directory to save plots.
    max_display : int
        Max features to show in plots.
    n_samples : int
        Number of background samples for KernelExplainer.
    """

    def __init__(self, report_dir: PathLike = "reports", max_display: int = 20, n_samples: int = 100):
        self.report_dir = Path(report_dir)
        ensure_dir(self.report_dir)
        self.max_display = max_display
        self.n_samples = n_samples
        self.explainer_ = None
        self.shap_values_ = None
        self.explainer_type_: Optional[str] = None

    # ------------------------------------------------------------------
    def explain(self, model, X, feature_names: Optional[List[str]] = None, model_name: str = "model") -> dict:
        """Compute SHAP values for *model* on *X* and generate plots.

        Returns a dict with ``explainer_type``, ``shap_values`` (ndarray), and
        ``plots`` (dict of plot name → path).
        """
        import shap

        X_arr = np.asarray(X, dtype=float)
        if feature_names is None:
            if hasattr(X, "columns"):
                feature_names = list(X.columns)
            else:
                feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]

        # Use .estimator only for ModelWrapper instances; sklearn ensembles
        # also have an .estimator attr (base estimator template) which is NOT
        # the fitted model we want to explain.
        from ..models.base import ModelWrapper
        estimator = model.estimator if isinstance(model, ModelWrapper) else model
        est_name = type(estimator).__name__

        explainer_type = self._select_explainer(est_name, estimator)
        plots: dict = {}

        try:
            if explainer_type == "tree":
                self.explainer_ = shap.TreeExplainer(estimator)
                self.shap_values_ = self.explainer_.shap_values(X_arr)
            elif explainer_type == "linear":
                self.explainer_ = shap.LinearExplainer(estimator, X_arr)
                self.shap_values_ = self.explainer_.shap_values(X_arr)
            else:
                # KernelExplainer fallback with a small background sample.
                bg = shap.sample(X_arr, min(self.n_samples, len(X_arr)))
                self.explainer_ = shap.KernelExplainer(estimator.predict, bg)
                self.shap_values_ = self.explainer_.shap_values(X_arr[: min(50, len(X_arr))])

            self.explainer_type_ = explainer_type
            plots = self._generate_plots(X_arr, feature_names, model_name)
            logger.info("SHAP explanation complete (explainer=%s)", explainer_type)
        except Exception as exc:
            logger.warning("SHAP explanation failed (%s): %s", explainer_type, exc)
            # Try KernelExplainer as last resort.
            try:
                bg = shap.sample(X_arr, min(self.n_samples, len(X_arr)))
                self.explainer_ = shap.KernelExplainer(estimator.predict, bg)
                self.shap_values_ = self.explainer_.shap_values(X_arr[: min(50, len(X_arr))])
                self.explainer_type_ = "kernel"
                plots = self._generate_plots(X_arr[: min(50, len(X_arr))], feature_names, model_name)
                logger.info("SHAP explanation complete via KernelExplainer fallback")
            except Exception as exc2:
                logger.warning("KernelExplainer fallback also failed: %s", exc2)

        return {
            "explainer_type": self.explainer_type_,
            "shap_values": self.shap_values_,
            "plots": plots,
        }

    # ------------------------------------------------------------------
    def _select_explainer(self, est_name: str, estimator) -> str:
        """Pick the explainer type based on the estimator class name."""
        if est_name in _TREE_MODELS:
            return "tree"
        if est_name in _LINEAR_MODELS:
            return "linear"
        return "kernel"

    def _generate_plots(self, X_arr, feature_names, model_name: str) -> dict:
        """Generate summary + waterfall plots. Returns dict of plot → path."""
        import shap

        plots: dict = {}
        sv = self.shap_values_

        # SHAP may return a list (multi-class) — take the last element.
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv)
        # Squeeze if needed.
        if sv.ndim == 3 and sv.shape[2] == 1:
            sv = sv.squeeze(axis=2)

        # Summary / beeswarm plot.
        try:
            fig = plt.figure(figsize=(8, 6))
            shap.summary_plot(sv, X_arr, feature_names=feature_names, show=False, max_display=self.max_display)
            path = self.report_dir / f"shap_summary_{model_name}.png"
            plt.savefig(path, dpi=100, bbox_inches="tight")
            plt.close("all")
            plots["summary"] = str(path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not generate SHAP summary plot: %s", exc)
            plt.close("all")

        # Bar plot (global importance).
        try:
            fig = plt.figure(figsize=(8, 5))
            shap.summary_plot(sv, X_arr, feature_names=feature_names, plot_type="bar", show=False, max_display=self.max_display)
            path = self.report_dir / f"shap_bar_{model_name}.png"
            plt.savefig(path, dpi=100, bbox_inches="tight")
            plt.close("all")
            plots["bar"] = str(path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not generate SHAP bar plot: %s", exc)
            plt.close("all")

        # Waterfall plot for a single prediction.
        try:
            if sv.ndim == 2 and len(sv) > 0:
                fig = plt.figure(figsize=(8, 6))
                expl_val = self.explainer_.expected_value
                if isinstance(expl_val, (list, np.ndarray)) and len(expl_val) > 1:
                    expl_val = expl_val[-1]
                shap.waterfall_plot(shap.Explanation(values=sv[0], base_values=expl_val, data=X_arr[0], feature_names=feature_names), show=False, max_display=self.max_display)
                path = self.report_dir / f"shap_waterfall_{model_name}.png"
                plt.savefig(path, dpi=100, bbox_inches="tight")
                plt.close("all")
                plots["waterfall"] = str(path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not generate SHAP waterfall plot: %s", exc)
            plt.close("all")

        return plots


__all__ = ["SHAPExplainer"]
