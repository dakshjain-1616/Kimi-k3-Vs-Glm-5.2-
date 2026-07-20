"""Cross-validation with seed-fixed reproducibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold

from automl.core.constants import TASK_CLASSIFICATION


def cross_validate_model(estimator, X: np.ndarray, y: pd.Series, task: str,
                         folds: int = 5, seed: int = 42,
                         scoring_fn=None) -> dict:
    """Returns per-fold scores plus mean/std. scoring_fn(y_true, y_pred_or_proba)
    -> float; defaults to accuracy (clf) / R² (reg)."""
    if scoring_fn is None:
        if task == TASK_CLASSIFICATION:
            from sklearn.metrics import accuracy_score
            scoring_fn = lambda yt, yp: accuracy_score(yt, yp)
        else:
            from sklearn.metrics import r2_score
            scoring_fn = lambda yt, yp: r2_score(yt, yp)

    min_class = y.value_counts().min() if task == TASK_CLASSIFICATION else folds + 1
    n_splits = int(min(folds, min_class)) if task == TASK_CLASSIFICATION else folds
    n_splits = max(2, n_splits)

    splitter = (StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                if task == TASK_CLASSIFICATION
                else KFold(n_splits=n_splits, shuffle=True, random_state=seed))

    scores = []
    for tr_idx, va_idx in splitter.split(X, y):
        est = clone(estimator)
        est.fit(X[tr_idx], y.iloc[tr_idx])
        preds = est.predict(X[va_idx])
        scores.append(float(scoring_fn(y.iloc[va_idx], preds)))

    return {"fold_scores": scores, "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)), "n_splits": n_splits}
