"""Model registry for mlforge — maps model names to wrapper classes.

Each entry is tagged with the set of supported task types so the factory can
filter models by task (classification vs regression).
"""

from __future__ import annotations

from typing import Dict, List, Set, Type

from .base import ModelWrapper
from .classifiers import (
    CatBoostWrapper,
    ExtraTreesWrapper,
    GradientBoostingWrapper,
    LightGBMWrapper,
    LogisticRegressionWrapper,
    RandomForestWrapper,
    SVMWrapper,
    XGBoostWrapper,
)
from .regressors import LinearRegressionWrapper

# Canonical registry: model name → wrapper class.
REGISTRY: Dict[str, Type[ModelWrapper]] = {
    # Classification-only
    "logistic_regression": LogisticRegressionWrapper,
    # Regression-only
    "linear_regression": LinearRegressionWrapper,
    # Dual-task (classification + regression)
    "random_forest": RandomForestWrapper,
    "xgboost": XGBoostWrapper,
    "lightgbm": LightGBMWrapper,
    "catboost": CatBoostWrapper,
    "extra_trees": ExtraTreesWrapper,
    "gradient_boosting": GradientBoostingWrapper,
    "svm": SVMWrapper,
}


def list_models() -> List[str]:
    """Return all registered model names."""
    return list(REGISTRY.keys())


def list_models_for_task(task: str) -> List[str]:
    """Return model names that support *task*."""
    return [name for name, cls in REGISTRY.items() if task in cls.supported_tasks]


def get_wrapper_class(name: str) -> Type[ModelWrapper]:
    """Return the wrapper class for *name* or raise ``KeyError``."""
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown model '{name}'. Available: {list_models()}"
        )
    return REGISTRY[name]


def supports_task(name: str, task: str) -> bool:
    """Return True if model *name* supports *task*."""
    cls = REGISTRY.get(name)
    return cls is not None and task in cls.supported_tasks


__all__ = [
    "REGISTRY",
    "list_models",
    "list_models_for_task",
    "get_wrapper_class",
    "supports_task",
]
