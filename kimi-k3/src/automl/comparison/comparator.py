"""Model comparison: train/tune each applicable model, rank, leaderboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from automl.core.config import AutoMLConfig
from automl.core.constants import TASK_CLASSIFICATION
from automl.core.logging import get_logger
from automl.core.utils import ensure_dir
from automl.evaluation.evaluator import compute_metrics
from automl.models.registry import get_applicable_models
from automl.tuning.optuna_tuner import tune_model

logger = get_logger()


def primary_metric(task: str, scoring: str | None = None) -> str:
    if scoring:
        return scoring
    return "roc_auc" if task == TASK_CLASSIFICATION else "r2"


def compare_models(X_train: np.ndarray, y_train: pd.Series,
                   X_val: np.ndarray, y_val: pd.Series,
                   task: str, cfg: AutoMLConfig,
                   class_weight: bool = False,
                   reports_dir: str | Path = "reports") -> dict[str, Any]:
    """Train (and optionally tune) every requested model; return a ranked
    leaderboard plus fitted models and their best params."""
    models = get_applicable_models(task, cfg.training.models)
    metric = primary_metric(task, cfg.tuning.scoring)
    rows, fitted, best_params = [], {}, {}

    for name, wrapper in models.items():
        logger.info(f"Training model: {name}")
        try:
            if cfg.tuning.enabled:
                tune_res = tune_model(wrapper, X_train, y_train, task,
                                      cfg.tuning, seed=cfg.random_seed,
                                      class_weight=class_weight)
                params = tune_res["best_params"]
                cv_score = tune_res["best_score"]
                n_trials = tune_res["n_trials"]
            else:
                params, cv_score, n_trials = {}, None, 0

            est = wrapper.build(params=params, seed=cfg.random_seed,
                                class_weight=class_weight, task=task)
            est.fit(X_train, y_train)
            val_metrics = compute_metrics(est, X_val, y_val, task)
            fitted[name] = est
            best_params[name] = params
            rows.append({
                "model": name,
                "cv_score": cv_score,
                "n_trials": n_trials,
                **{f"val_{k}": v for k, v in val_metrics.items()
                   if isinstance(v, (int, float))},
            })
            logger.info(f"{name}: val_{metric}={val_metrics.get(metric)}")
        except Exception as e:  # one bad model must not kill the comparison
            logger.error(f"Model {name} failed: {e}")
            rows.append({"model": name, "error": str(e)})

    leaderboard = pd.DataFrame(rows)
    rank_col = f"val_{metric}"
    if rank_col in leaderboard.columns:
        leaderboard = leaderboard.sort_values(rank_col, ascending=False,
                                              na_position="last").reset_index(drop=True)

    out = ensure_dir(reports_dir)
    leaderboard_path = out / "leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    # leaderboard plot
    plot_path = None
    if rank_col in leaderboard.columns and leaderboard[rank_col].notna().any():
        fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(leaderboard))))
        leaderboard.plot.barh(x="model", y=rank_col, ax=ax, legend=False,
                              color="#1f77b4")
        ax.set_title(f"Model comparison — {rank_col}")
        ax.invert_yaxis()
        fig.tight_layout()
        plot_path = out / "leaderboard.png"
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)

    best_name = (leaderboard.dropna(subset=[rank_col]).iloc[0]["model"]
                 if rank_col in leaderboard.columns
                 and leaderboard[rank_col].notna().any() else None)

    return {
        "leaderboard": leaderboard,
        "leaderboard_path": str(leaderboard_path),
        "leaderboard_plot": str(plot_path) if plot_path else None,
        "fitted_models": fitted,
        "best_params": best_params,
        "best_model_name": best_name,
        "primary_metric": metric,
    }
