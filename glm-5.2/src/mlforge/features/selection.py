"""Feature selection for mlforge — SelectKBest, variance threshold, correlation filter, model-based."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression, mutual_info_classif, mutual_info_regression

from ..utils import get_logger

logger = get_logger("features.selection")


# ---------------------------------------------------------------------------
# Correlation filter
# ---------------------------------------------------------------------------


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop features whose absolute correlation exceeds a threshold.

    Among a pair of highly-correlated features, the one with the *lower*
    average absolute correlation with all other features is dropped.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold
        self.cols_to_keep_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [c for c in upper.columns if any(upper[c] > self.threshold)]
        self.cols_to_keep_ = [c for c in X.columns if c not in to_drop]
        logger.info("CorrelationFilter: keeping %d / %d features", len(self.cols_to_keep_), X.shape[1])
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.cols_to_keep_]
        df = pd.DataFrame(X)
        return df.iloc[:, [i for i, _ in enumerate(df.columns) if _ in self.cols_to_keep_]].values


# ---------------------------------------------------------------------------
# Model-based selection
# ---------------------------------------------------------------------------


class ModelBasedSelector(BaseEstimator, TransformerMixin):
    """Select features using a model's ``feature_importances_``.

    Keeps the top ``k`` features by importance (or all if ``k`` is None).
    """

    def __init__(self, estimator=None, k: Optional[int] = 10):
        self.estimator = estimator
        self.k = k
        self.idx_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        est = self.estimator
        if est is None:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            n_unique = len(np.unique(y))
            est = (
                RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
                if n_unique <= 20
                else RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
            )
        est.fit(X, y)
        importances = getattr(est, "feature_importances_", None)
        if importances is None:
            importances = np.abs(getattr(est, "coef_", np.ones(X.shape[1])))
        k = self.k if self.k is not None else len(importances)
        k = min(k, len(importances))
        self.idx_ = np.argsort(importances)[::-1][:k]
        logger.info("ModelBasedSelector: selected %d features", k)
        return self

    def transform(self, X):
        return X[:, self.idx_]


# ---------------------------------------------------------------------------
# Unified selector builder
# ---------------------------------------------------------------------------


def build_selector(
    strategy: str = "auto",
    task: str = "classification",
    k: Optional[int] = None,
    variance_threshold: float = 0.01,
    correlation_threshold: float = 0.95,
    n_features: Optional[int] = None,
) -> Optional[BaseEstimator]:
    """Build a feature-selection transformer by strategy.

    Returns ``None`` if strategy is ``none``.
    """
    if strategy in ("none",):
        return None
    if strategy == "variance":
        return VarianceThreshold(threshold=variance_threshold)
    if strategy == "correlation":
        return CorrelationFilter(threshold=correlation_threshold)
    if strategy == "kbest":
        score_func = f_classif if task == "classification" else f_regression
        k_val = n_features if n_features else k
        k_val = k_val if k_val else "all"
        return SelectKBest(score_func=score_func, k=k_val)
    if strategy == "model":
        return ModelBasedSelector(k=n_features)
    if strategy == "auto":
        # Auto: variance threshold + correlation filter as a light pass.
        # We return a variance threshold; correlation handled separately in engine.
        return VarianceThreshold(threshold=variance_threshold)
    raise ValueError(f"Unknown selection strategy '{strategy}'")


__all__ = ["CorrelationFilter", "ModelBasedSelector", "build_selector"]
