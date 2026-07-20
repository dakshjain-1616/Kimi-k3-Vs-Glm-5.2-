"""Per-model hyperparameter search spaces for Optuna.

Each function takes an ``optuna.Trial`` and returns a dict of suggested
hyperparameters for the corresponding model. The functions are keyed by model
name so the tuner can look them up dynamically.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import optuna

from ..utils import get_logger

logger = get_logger("tuning.search_space")

# Type alias: a search-space function maps a Trial → params dict.
SearchSpaceFunc = Callable[[optuna.Trial], Dict[str, Any]]


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------


def _logistic_regression(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "max_iter": 1000,
        "random_state": 42,
        "n_jobs": -1,
    }


def _linear_regression(trial: optuna.Trial) -> Dict[str, Any]:
    return {}


def _random_forest(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "random_state": 42,
        "n_jobs": -1,
    }


def _xgboost(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 0,
        "tree_method": "hist",
    }


def _lightgbm(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 15),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }


def _catboost(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "iterations": trial.suggest_int("iterations", 50, 300, step=50),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
        "random_state": 42,
        "verbose": 0,
        "allow_writing_files": False,
    }


def _extra_trees(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "random_state": 42,
        "n_jobs": -1,
    }


def _gradient_boosting(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "random_state": 42,
    }


def _svm(trial: optuna.Trial) -> Dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "kernel": trial.suggest_categorical("kernel", ["rbf", "linear", "poly"]),
        "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        "probability": True,
        "random_state": 42,
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SEARCH_SPACES: Dict[str, SearchSpaceFunc] = {
    "logistic_regression": _logistic_regression,
    "linear_regression": _linear_regression,
    "random_forest": _random_forest,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
    "catboost": _catboost,
    "extra_trees": _extra_trees,
    "gradient_boosting": _gradient_boosting,
    "svm": _svm,
}


def get_search_space(name: str) -> SearchSpaceFunc:
    """Return the search-space function for model *name*."""
    if name not in SEARCH_SPACES:
        raise KeyError(f"No search space defined for model '{name}'.")
    return SEARCH_SPACES[name]


def has_search_space(name: str) -> bool:
    """Return True if a search space is defined for *name*."""
    return name in SEARCH_SPACES


__all__ = ["SEARCH_SPACES", "get_search_space", "has_search_space", "SearchSpaceFunc"]
