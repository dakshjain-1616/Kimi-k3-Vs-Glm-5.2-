"""Explainability: SHAP + permutation importance + built-in importances.

- Tree-based models: shap.TreeExplainer (exact, fast).
- Others: permutation importance (model-agnostic, robust).
Outputs are written to reports/explanations/: SHAP summary PNG, SHAP bar
PNG, permutation importance CSV/PNG, and a markdown explanation report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from automl.core.constants import TASK_CLASSIFICATION
from automl.core.logging import get_logger
from automl.core.utils import ensure_dir

logger = get_logger()


def explain_model(model, X: np.ndarray, y: pd.Series, task: str,
                  feature_names: list[str], is_tree_based: bool = True,
                  shap_sample_size: int = 500, permutation_repeats: int = 10,
                  seed: int = 42,
                  output_dir: str | Path = "reports/explanations") -> dict[str, Any]:
    out = ensure_dir(output_dir)
    artifacts: list[str] = []

    rng = np.random.RandomState(seed)
    if X.shape[0] > shap_sample_size:
        idx = rng.choice(X.shape[0], shap_sample_size, replace=False)
        X_s, y_s = X[idx], y.iloc[idx]
    else:
        X_s, y_s = X, y

    # ---- SHAP ----
    shap_done = False
    try:
        import shap
        if is_tree_based:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_s)
        else:
            background = shap.kmeans(X_s, min(25, len(X_s)))
            predict_fn = (model.predict_proba
                          if task == TASK_CLASSIFICATION and hasattr(model, "predict_proba")
                          else model.predict)
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X_s[:100], nsamples=100)
            X_s = X_s[:100]
            y_s = y_s.iloc[:100]

        # normalise to 2D (binary clf may return list / 3D array)
        vals = shap_values
        if isinstance(vals, list):
            vals = vals[1] if len(vals) == 2 else vals[0]
        vals = np.asarray(vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1] if vals.shape[2] == 2 else vals[:, :, 0]

        shap.summary_plot(vals, X_s, feature_names=feature_names, show=False)
        p = out / "shap_summary.png"
        plt.gcf().savefig(p, dpi=120, bbox_inches="tight"); plt.close("all")
        artifacts.append(str(p))

        shap.summary_plot(vals, X_s, feature_names=feature_names,
                          plot_type="bar", show=False)
        p = out / "shap_bar.png"
        plt.gcf().savefig(p, dpi=120, bbox_inches="tight"); plt.close("all")
        artifacts.append(str(p))
        shap_done = True
    except Exception as e:
        logger.warning(f"SHAP explanation failed ({e}); falling back to permutation only")

    # ---- permutation importance (always, model-agnostic) ----
    scoring = "roc_auc" if task == TASK_CLASSIFICATION else "r2"
    perm = permutation_importance(model, X_s, y_s, n_repeats=permutation_repeats,
                                  random_state=seed, scoring=scoring, n_jobs=-1)
    perm_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    perm_path = out / "permutation_importance.csv"
    perm_df.to_csv(perm_path, index=False)
    artifacts.append(str(perm_path))

    top = perm_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(top))))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
            color="#2ca02c")
    ax.set_title("Permutation importance (top 20)")
    fig.tight_layout()
    p = out / "permutation_importance.png"
    fig.savefig(p, dpi=120); plt.close(fig)
    artifacts.append(str(p))

    # ---- built-in feature importance ----
    builtin_path = None
    importances = getattr(model, "feature_importances_", None)
    if importances is not None and len(importances) == len(feature_names):
        imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False)
        builtin_path = out / "builtin_feature_importance.csv"
        imp_df.to_csv(builtin_path, index=False)
        artifacts.append(str(builtin_path))

    # ---- markdown report ----
    report_path = out / "explanation_report.md"
    lines = [
        "# Model Explanation Report",
        "",
        f"- Task: **{task}**",
        f"- Explainer: **{'SHAP TreeExplainer' if shap_done and is_tree_based else ('SHAP KernelExplainer' if shap_done else 'Permutation importance (fallback)')}**",
        f"- Sample size used: {len(X_s)}",
        "",
        "## Top 10 features (permutation importance)",
        "",
        "| Rank | Feature | Importance (mean ± std) |",
        "|---|---|---|",
    ]
    for i, row in enumerate(perm_df.head(10).itertuples(), 1):
        lines.append(f"| {i} | {row.feature} | {row.importance_mean:.4f} ± {row.importance_std:.4f} |")
    lines += ["", "## Artifacts", ""] + [f"- `{a}`" for a in artifacts]
    report_path.write_text("\n".join(lines))
    artifacts.append(str(report_path))

    return {
        "shap_used": shap_done,
        "permutation_importance": perm_df,
        "artifacts": artifacts,
        "report_path": str(report_path),
    }
