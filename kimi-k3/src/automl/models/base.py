"""Base model wrapper interface.

Every model in the framework is wrapped behind this interface so the
pipeline never touches library-specific APIs. Wrappers declare:
- name, task_types they apply to
- build(params, seed, class_weight) -> estimator
- optuna_search_space(trial) -> params for tuning
"""

from __future__ import annotations

from typing import Any, Optional


class BaseModelWrapper:
    name: str = "base"
    task_types: tuple[str, ...] = ("classification", "regression")
    supports_class_weight: bool = False
    is_tree_based: bool = False

    def build(self, params: Optional[dict[str, Any]] = None, seed: int = 42,
              class_weight: bool = False):
        raise NotImplementedError

    def default_params(self, seed: int = 42) -> dict[str, Any]:
        return {"random_state": seed}

    def optuna_search_space(self, trial) -> dict[str, Any]:
        """Suggest hyperparameters for one Optuna trial."""
        return {}

    def supports_proba(self) -> bool:
        return True
