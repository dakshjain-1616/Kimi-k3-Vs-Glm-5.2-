"""Model wrapper abstractions for mlforge.

The :class:`ModelWrapper` ABC provides a uniform interface (fit, predict,
predict_proba, get_params, set_params, feature_importances_) over the
heterogeneous sklearn / xgboost / lightgbm / catboost estimators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from ..utils import get_logger

logger = get_logger("models.base")


class ModelWrapper(ABC):
    """Abstract base class wrapping a concrete estimator.

    Subclasses set ``self.estimator`` in ``__init__`` and implement
    :meth:`_default_params`.
    """

    #: Class-level name used in the registry.
    name: str = "base"
    #: Task types supported: {"classification", "regression"}.
    supported_tasks: set = {"classification", "regression"}

    def __init__(self, task: str = "classification", **params: Any):
        self.task = task
        self.params: Dict[str, Any] = {**self._default_params(), **params}
        self.estimator = self._build_estimator()
        self._fitted = False

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------
    @abstractmethod
    def _default_params(self) -> Dict[str, Any]:
        """Return default hyperparameters for this model."""

    @abstractmethod
    def _build_estimator(self):
        """Construct and return the underlying estimator object."""

    # ------------------------------------------------------------------
    # Uniform API
    # ------------------------------------------------------------------
    def fit(self, X, y, **fit_kwargs):
        """Fit the underlying estimator on *X*, *y*."""
        self.estimator.fit(X, y, **fit_kwargs)
        self._fitted = True
        logger.info("Fitted %s (%s)", self.name, self.task)
        return self

    def predict(self, X):
        """Return predicted labels / values for *X*."""
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Return class probabilities for *X* (classification only)."""
        if not hasattr(self.estimator, "predict_proba"):
            raise AttributeError(f"{self.name} does not support predict_proba.")
        return self.estimator.predict_proba(X)

    def get_params(self) -> Dict[str, Any]:
        """Return the hyperparameters of this wrapper."""
        return dict(self.params)

    def set_params(self, **params: Any) -> "ModelWrapper":
        """Set hyperparameters and rebuild the estimator if not yet fitted."""
        self.params.update(params)
        if not self._fitted:
            self.estimator = self._build_estimator()
        else:
            # If already fitted, try to set params on the estimator directly.
            try:
                self.estimator.set_params(**params)
            except Exception:
                self.estimator = self._build_estimator()
                self._fitted = False
        return self

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        """Return feature importances if the underlying model supports them."""
        if hasattr(self.estimator, "feature_importances_"):
            return self.estimator.feature_importances_
        if hasattr(self.estimator, "coef_"):
            coef = self.estimator.coef_
            if coef.ndim == 1:
                return np.abs(coef)
            return np.abs(coef).mean(axis=0)
        return None

    @property
    def classes_(self):
        """Return class labels for classification models."""
        return getattr(self.estimator, "classes_", None)

    @property
    def estimator_name(self) -> str:
        """Return the class name of the underlying estimator."""
        return type(self.estimator).__name__

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, task={self.task!r})"


__all__ = ["ModelWrapper"]
