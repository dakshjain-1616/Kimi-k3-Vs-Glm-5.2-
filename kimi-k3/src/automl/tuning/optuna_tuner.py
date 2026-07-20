"""Hyperparameter optimization with Optuna.

Strategies:
- bayesian: TPE sampler with MedianPruner (early-stops hopeless trials)
- random: RandomSampler

Each trial trains the model with cross-validation and returns the mean CV
score, so selected hyperparameters are robust rather than overfit to one
split. Budget is configurable via n_trials and/or wall-clock timeout.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import optuna
import pandas as pd

from automl.core.config import TuningConfig
from automl.core.constants import TASK_CLASSIFICATION
from automl.cross_validation.cv import cross_validate_model
from automl.models.base import BaseModelWrapper

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _default_scoring_fn(task: str):
    if task == TASK_CLASSIFICATION:
        from sklearn.metrics import roc_auc_score

        def score(y_true, y_pred):
            return roc_auc_score(y_true, y_pred)
        return score
    from sklearn.metrics import r2_score
    return lambda yt, yp: r2_score(yt, yp)


def tune_model(wrapper: BaseModelWrapper, X: np.ndarray, y: pd.Series,
               task: str, cfg: TuningConfig, seed: int = 42,
               class_weight: bool = False,
               scoring_fn=None) -> dict[str, Any]:
    """Run Optuna search; returns best_params, best_score, n_trials run."""
    scoring_fn = scoring_fn or _default_scoring_fn(task)
    use_proba = task == TASK_CLASSIFICATION

    def objective(trial: optuna.Trial) -> float:
        params = wrapper.optuna_search_space(trial)
        est = wrapper.build(params=params, seed=seed, class_weight=class_weight,
                            task=task)
        splitter_seed = seed + trial.number  # varies folds slightly across trials
        # score with probability estimates for roc_auc on classification
        from sklearn.base import clone
        from sklearn.model_selection import KFold, StratifiedKFold

        if task == TASK_CLASSIFICATION:
            n_splits = max(2, min(cfg.cv_folds, int(y.value_counts().min())))
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                       random_state=seed)
        else:
            n_splits = cfg.cv_folds
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

        scores = []
        for tr_idx, va_idx in splitter.split(X, y):
            m = clone(est)
            m.fit(X[tr_idx], y.iloc[tr_idx])
            if use_proba and hasattr(m, "predict_proba"):
                proba = m.predict_proba(X[va_idx])
                pred = proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba
            else:
                pred = m.predict(X[va_idx])
            scores.append(float(scoring_fn(y.iloc[va_idx], pred)))
            trial.report(np.mean(scores), step=len(scores))
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    sampler = (optuna.samplers.TPESampler(seed=seed)
               if cfg.strategy == "bayesian"
               else optuna.samplers.RandomSampler(seed=seed))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout,
                   show_progress_bar=False)

    return {
        "best_params": study.best_params,
        "best_score": float(study.best_value),
        "n_trials": len(study.trials),
        "study": study,
    }
