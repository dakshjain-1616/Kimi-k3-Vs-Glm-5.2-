"""ModelRegistry: maps task type -> applicable model wrappers.

Each :class:`ModelWrapper` declares:
- ``key``: config-facing identifier
- ``task_types``: which tasks it supports
- ``build(params, seed, class_weights)``: instantiate the estimator
- ``search_space(trial)``: Optuna hyperparameter search space

Adding a new model = subclass ``ModelWrapper`` + ``@ModelRegistry.register``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from mlforge.core.logging import get_logger

logger = get_logger("models.registry")

N_JOBS = 4  # sandbox has 4 CPU cores


class ModelWrapper(ABC):
    """Base class for all model wrappers."""

    key: ClassVar[str]
    name: ClassVar[str]
    task_types: ClassVar[tuple[str, ...]]
    supports_class_weight: ClassVar[bool] = False
    is_tree_based: ClassVar[bool] = False

    def __init__(self, task_type: str) -> None:
        if task_type not in self.task_types:
            raise ValueError(f"{self.key} does not support task '{task_type}'")
        self.task_type = task_type

    # ------------------------------------------------------------------
    @abstractmethod
    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        """Return an unfitted estimator configured with ``params``."""

    @abstractmethod
    def search_space(self, trial) -> dict[str, Any]:
        """Sample a hyperparameter dict from an Optuna trial."""

    def default_params(self) -> dict[str, Any]:
        """Params used when HPO is disabled."""
        return {}


class ModelRegistry:
    """Global registry of model wrappers keyed by their config identifier."""

    _wrappers: ClassVar[dict[str, type[ModelWrapper]]] = {}

    @classmethod
    def register(cls, wrapper_cls: type[ModelWrapper]) -> type[ModelWrapper]:
        cls._wrappers[wrapper_cls.key] = wrapper_cls
        return wrapper_cls

    @classmethod
    def get_models(
        cls,
        task_type: str,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
    ) -> dict[str, ModelWrapper]:
        """Return instantiated wrappers applicable to ``task_type``.

        ``include`` (non-empty) restricts to those keys; ``exclude`` removes keys.
        """
        # import zoo lazily to avoid circulars and register everything
        import mlforge.models.zoo  # noqa: F401

        selected: dict[str, ModelWrapper] = {}
        for key, wcls in cls._wrappers.items():
            if task_type not in wcls.task_types:
                continue
            if include and key not in include:
                continue
            if exclude and key in exclude:
                continue
            selected[key] = wcls(task_type)
        logger.info("Registry selected %d models for %s: %s", len(selected), task_type,
                    sorted(selected))
        return selected

    @classmethod
    def available_keys(cls, task_type: str | None = None) -> list[str]:
        import mlforge.models.zoo  # noqa: F401

        if task_type is None:
            return sorted(cls._wrappers)
        return sorted(k for k, w in cls._wrappers.items() if task_type in w.task_types)
