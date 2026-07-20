"""Regressor model wrappers for mlforge.

The classifier wrappers in :mod:`mlforge.models.classifiers` already support
both tasks (they branch on ``self.task``). This module provides thin
regression-specific aliases so that the registry can map regression model
names to wrappers with ``task="regression"`` as the default.

Wraps 8 regressors: LinearRegression (regression analogue of Logistic
Regression), RandomForest, XGBoost, LightGBM, CatBoost, ExtraTrees,
GradientBoosting, SVM.
"""

from __future__ import annotations

from typing import Any, Dict

from .base import ModelWrapper


class LinearRegressionWrapper(ModelWrapper):
    """Linear regression (regression analogue of logistic regression)."""

    name = "linear_regression"
    supported_tasks = {"regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {}

    def _build_estimator(self):
        from sklearn.linear_model import LinearRegression

        return LinearRegression(**self.params)


# Reuse the dual-task wrappers for regression by setting task default.
from .classifiers import (  # noqa: E402,F401
    RandomForestWrapper,
    XGBoostWrapper,
    LightGBMWrapper,
    CatBoostWrapper,
    ExtraTreesWrapper,
    GradientBoostingWrapper,
    SVMWrapper,
)


__all__ = [
    "LinearRegressionWrapper",
    "RandomForestWrapper",
    "XGBoostWrapper",
    "LightGBMWrapper",
    "CatBoostWrapper",
    "ExtraTreesWrapper",
    "GradientBoostingWrapper",
    "SVMWrapper",
]
