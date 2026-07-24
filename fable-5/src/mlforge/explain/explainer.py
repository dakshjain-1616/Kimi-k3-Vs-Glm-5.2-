"""Explainer: SHAP + native feature importance + permutation importance.

Operates on a fitted mlforge pipeline (preprocess -> [smote] -> model).
SHAP uses TreeExplainer for tree models with a Kernel/Linear fallback,
sampled to <= ``max_shap_samples`` rows for CPU friendliness.
Outputs: shap_summary.png, importance CSVs + bar charts, and a combined
markdown report under the given output directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from mlforge.core.logging import get_logger

logger = get_logger("explain.explainer")


class Explainer:
    """Generate explanation reports for a fitted pipeline."""

    def __init__(
        self,
        task_type: str,
        output_dir: str | Path,
        max_shap_samples: int = 200,
        seed: int = 42,
    ) -> None:
        self.task_type = task_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shap_samples = max_shap_samples
        self.seed = seed

    # ------------------------------------------------------------------
    def explain(self, pipeline, X, y, model_name: str = "model") -> dict[str, Any]:
        """Run all explainers; returns a summary dict and writes artifacts."""
        preprocessor = pipeline.named_steps["preprocess"]
        model = pipeline.named_steps["model"]
        feature_names = self._feature_names(preprocessor)

        results: dict[str, Any] = {"model": model_name}

        native = self._native_importance(model, feature_names)
        if native is not None:
            results["native_importance"] = self._save_importance(
                native, "feature_importance", "Native Feature Importance"
            )

        perm = self._permutation_importance(pipeline, X, y)
        results["permutation_importance"] = self._save_importance(
            perm, "permutation_importance", "Permutation Importance (original features)"
        )

        shap_info = self._shap(model, preprocessor, X, feature_names)
        if shap_info is not None:
            results["shap"] = shap_info

        self._write_report(results, model_name)
        return results

    # ------------------------------------------------------------------
    @staticmethod
    def _feature_names(preprocessor) -> list[str]:
        try:
            return [str(n) for n in preprocessor.get_feature_names_out()]
        except Exception:
            return []

    # ------------------------------------------------------------------
    def _native_importance(self, model, feature_names) -> Optional[pd.Series]:
        values = None
        if hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        if values is None:
            logger.info("Model has no native importance attribute — skipping")
            return None
        names = feature_names if len(feature_names) == len(values) else [
            f"f{i}" for i in range(len(values))
        ]
        return pd.Series(values, index=names).sort_values(ascending=False)

    # ------------------------------------------------------------------
    def _permutation_importance(self, pipeline, X, y) -> pd.Series:
        """Permutation importance on the FULL pipeline => original feature space."""
        n = min(len(X), 500)
        rng = np.random.RandomState(self.seed)
        idx = rng.choice(len(X), size=n, replace=False)
        Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        ys = y.iloc[idx] if hasattr(y, "iloc") else y[idx]
        result = permutation_importance(
            pipeline, Xs, ys, n_repeats=5, random_state=self.seed, n_jobs=1
        )
        names = list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])]
        return pd.Series(result.importances_mean, index=names).sort_values(ascending=False)

    # ------------------------------------------------------------------
    def _shap(self, model, preprocessor, X, feature_names) -> Optional[dict[str, Any]]:
        import shap

        n = min(len(X), self.max_shap_samples)
        rng = np.random.RandomState(self.seed)
        idx = rng.choice(len(X), size=n, replace=False)
        Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        Xt = preprocessor.transform(Xs)
        Xt = np.asarray(Xt, dtype=float)
        if not feature_names or len(feature_names) != Xt.shape[1]:
            feature_names = [f"f{i}" for i in range(Xt.shape[1])]

        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(Xt)
        except Exception:
            try:
                if hasattr(model, "coef_"):
                    explainer = shap.LinearExplainer(model, Xt)
                    shap_values = explainer.shap_values(Xt)
                else:
                    bg = shap.kmeans(Xt, 10)
                    fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
                    explainer = shap.KernelExplainer(fn, bg)
                    shap_values = explainer.shap_values(Xt[: min(50, n)], silent=True)
                    Xt = Xt[: min(50, n)]
            except Exception as exc:
                logger.warning("SHAP failed for this model: %s — skipping", exc)
                return None

        # Normalize to a 2-D matrix (samples x features) for the summary plot.
        sv = shap_values
        if isinstance(sv, list):  # per-class list -> use positive/last class
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:  # (samples, features, classes) -> last class
            sv = sv[:, :, -1]

        fig = plt.figure(figsize=(9, 6))
        shap.summary_plot(sv, Xt, feature_names=feature_names, show=False, max_display=20)
        path = self.output_dir / "shap_summary.png"
        plt.tight_layout()
        plt.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)

        mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feature_names).sort_values(
            ascending=False
        )
        csv_path = self.output_dir / "shap_importance.csv"
        mean_abs.rename("mean_abs_shap").to_csv(csv_path)
        logger.info("SHAP summary saved (%d samples, %d features)", sv.shape[0], sv.shape[1])
        return {
            "plot": str(path),
            "csv": str(csv_path),
            "top_features": mean_abs.head(10).round(6).to_dict(),
            "n_samples": int(sv.shape[0]),
        }

    # ------------------------------------------------------------------
    def _save_importance(self, series: pd.Series, stem: str, title: str) -> dict[str, Any]:
        csv_path = self.output_dir / f"{stem}.csv"
        series.rename("importance").to_csv(csv_path)

        top = series.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(top))))
        ax.barh(top.index.astype(str), top.values)
        ax.set_title(title)
        ax.set_xlabel("Importance")
        fig.tight_layout()
        png_path = self.output_dir / f"{stem}.png"
        fig.savefig(png_path, dpi=110)
        plt.close(fig)
        logger.info("Saved %s (csv + png)", stem)
        return {
            "csv": str(csv_path),
            "plot": str(png_path),
            "top_features": series.head(10).round(6).to_dict(),
        }

    # ------------------------------------------------------------------
    def _write_report(self, results: dict[str, Any], model_name: str) -> None:
        lines = [f"# Explanation Report — {model_name}", ""]
        for section in ("shap", "native_importance", "permutation_importance"):
            info = results.get(section)
            if not info:
                continue
            lines.append(f"## {section.replace('_', ' ').title()}")
            lines.append("")
            lines.append("| Feature | Importance |")
            lines.append("|---------|------------|")
            for feat, val in info.get("top_features", {}).items():
                lines.append(f"| {feat} | {val} |")
            if info.get("plot"):
                lines.append("")
                lines.append(f"![{section}]({Path(info['plot']).name})")
            lines.append("")
        report_path = self.output_dir / "explanation_report.md"
        report_path.write_text("\n".join(lines))
        (self.output_dir / "explanation_summary.json").write_text(
            json.dumps(
                {
                    k: (v.get("top_features") if isinstance(v, dict) else v)
                    for k, v in results.items()
                },
                indent=2,
            )
        )
        logger.info("Wrote explanation report %s", report_path)
