"""Class imbalance handling for mlforge — SMOTE, RandomUnderSampler, class_weight."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import get_logger

logger = get_logger("features.imbalance")


def select_imbalance_strategy(
    strategy: str,
    task: str,
    y_train: pd.Series,
) -> str:
    """Resolve an imbalance strategy (``auto`` → concrete choice).

    For regression, imbalance handling is not applicable → ``none``.
    For classification, ``auto`` picks ``smote`` if the minority class is
    < 30% of the majority, else ``class_weight``.
    """
    if task != "classification":
        return "none"
    if strategy != "auto":
        return strategy
    counts = y_train.value_counts()
    if len(counts) < 2:
        return "none"
    ratio = counts.min() / counts.max()
    if ratio < 0.3:
        return "smote"
    return "class_weight"


def apply_resampling(
    strategy: str,
    X: pd.DataFrame,
    y: pd.Series,
    sampling_strategy: Optional[str] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply resampling (SMOTE / undersample) and return resampled X, y.

    For ``class_weight`` and ``none``, returns X, y unchanged.
    """
    strategy = select_imbalance_strategy(strategy, "classification", y)
    if strategy in ("none", "class_weight"):
        return X, y

    if strategy == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(
            sampling_strategy=sampling_strategy or "auto",
            random_state=random_state,
            k_neighbors=min(5, max(1, int(y.value_counts().min()) - 1)),
        )
    elif strategy == "undersample":
        from imblearn.under_sampling import RandomUnderSampler

        sampler = RandomUnderSampler(
            sampling_strategy=sampling_strategy or "auto",
            random_state=random_state,
        )
    else:
        return X, y

    X_res, y_res = sampler.fit_resample(X, y)
    logger.info("Resampling (%s): %d -> %d samples", strategy, len(X), len(X_res))
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)


def compute_class_weights(y: pd.Series) -> dict:
    """Compute balanced class weights for use with ``class_weight`` param."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


__all__ = [
    "select_imbalance_strategy",
    "apply_resampling",
    "compute_class_weights",
]
