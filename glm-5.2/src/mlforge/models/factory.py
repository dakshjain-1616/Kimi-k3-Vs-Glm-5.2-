"""Model factory for mlforge — creates model wrappers by name + task type."""

from __future__ import annotations

from typing import Any, Dict, List

from ..utils import get_logger
from .base import ModelWrapper
from .registry import REGISTRY, get_wrapper_class, list_models_for_task, supports_task

logger = get_logger("models.factory")


class ModelFactory:
    """Factory for creating :class:`ModelWrapper` instances.

    Usage::

        wrapper = ModelFactory.create("random_forest", "classification", n_estimators=100)
        wrapper.fit(X_train, y_train)
        preds = wrapper.predict(X_test)
    """

    @staticmethod
    def create(
        name: str,
        task: str = "classification",
        params: Dict[str, Any] = None,
        **kwargs: Any,
    ) -> ModelWrapper:
        """Create a model wrapper by *name* for *task*.

        Parameters
        ----------
        name : str
            Registered model name (e.g. ``"random_forest"``).
        task : str
            ``"classification"`` or ``"regression"``.
        params : dict, optional
            Hyperparameters to override defaults.
        **kwargs
            Additional keyword params (merged with *params*).

        Returns
        -------
        ModelWrapper
        """
        cls = get_wrapper_class(name)
        if not supports_task(name, task):
            raise ValueError(
                f"Model '{name}' does not support task '{task}'. "
                f"Supported tasks: {cls.supported_tasks}"
            )
        merged: Dict[str, Any] = {}
        if params:
            merged.update(params)
        merged.update(kwargs)
        wrapper = cls(task=task, **merged)
        logger.info("Created %s wrapper for %s (params=%s)", name, task, merged)
        return wrapper

    @staticmethod
    def create_all(
        names: List[str],
        task: str = "classification",
        params: Dict[str, Any] = None,
    ) -> Dict[str, ModelWrapper]:
        """Create wrappers for a list of model names.

        Returns a dict mapping name → wrapper. Models that don't support the
        task are skipped with a warning.
        """
        wrappers: Dict[str, ModelWrapper] = {}
        for name in names:
            if not supports_task(name, task):
                logger.warning("Skipping '%s' — does not support %s.", name, task)
                continue
            wrappers[name] = ModelFactory.create(name, task, params)
        return wrappers

    @staticmethod
    def available_models(task: str = None) -> List[str]:
        """Return available model names, optionally filtered by *task*."""
        if task is None:
            return list(REGISTRY.keys())
        return list_models_for_task(task)


__all__ = ["ModelFactory"]
