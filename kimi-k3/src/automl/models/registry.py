"""Model registry: all supported models for classification and regression.

To add a new model: create a BaseModelWrapper subclass and register it
here — the pipeline, tuner, and CLI pick it up automatically.
"""

from __future__ import annotations

from typing import Any, Optional

from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from automl.models.base import BaseModelWrapper

TASK_CLF = "classification"
TASK_REG = "regression"


class LogisticRegressionWrapper(BaseModelWrapper):
    name = "logistic_regression"
    task_types = (TASK_CLF,)
    supports_class_weight = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"max_iter": 2000, "random_state": seed,
             "class_weight": "balanced" if class_weight else None}
        p.update(params or {})
        return LogisticRegression(**p)

    def optuna_search_space(self, trial):
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True),
                "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"])}


class LinearRegressionWrapper(BaseModelWrapper):
    name = "linear_regression"
    task_types = (TASK_REG,)
    supports_proba = lambda self: False

    def build(self, params=None, seed=42, class_weight=False, task=TASK_REG):
        return LinearRegression(**(params or {}))

    def optuna_search_space(self, trial):
        return {}


class RandomForestWrapper(BaseModelWrapper):
    name = "random_forest"
    task_types = (TASK_CLF, TASK_REG)
    supports_class_weight = True
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"n_estimators": 200, "random_state": seed, "n_jobs": -1}
        if class_weight and task == TASK_CLF:
            p["class_weight"] = "balanced"
        p.update(params or {})
        cls = RandomForestClassifier if task == TASK_CLF else RandomForestRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }


class ExtraTreesWrapper(BaseModelWrapper):
    name = "extra_trees"
    task_types = (TASK_CLF, TASK_REG)
    supports_class_weight = True
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"n_estimators": 200, "random_state": seed, "n_jobs": -1}
        if class_weight and task == TASK_CLF:
            p["class_weight"] = "balanced"
        p.update(params or {})
        cls = ExtraTreesClassifier if task == TASK_CLF else ExtraTreesRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }


class GradientBoostingWrapper(BaseModelWrapper):
    name = "gradient_boosting"
    task_types = (TASK_CLF, TASK_REG)
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"random_state": seed}
        p.update(params or {})
        cls = GradientBoostingClassifier if task == TASK_CLF else GradientBoostingRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }


class XGBoostWrapper(BaseModelWrapper):
    name = "xgboost"
    task_types = (TASK_CLF, TASK_REG)
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"random_state": seed, "n_jobs": -1, "verbosity": 0}
        if task == TASK_CLF:
            p["eval_metric"] = "logloss"
        p.update(params or {})
        cls = XGBClassifier if task == TASK_CLF else XGBRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }


class LightGBMWrapper(BaseModelWrapper):
    name = "lightgbm"
    task_types = (TASK_CLF, TASK_REG)
    supports_class_weight = True
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"random_state": seed, "n_jobs": -1, "verbose": -1}
        if class_weight and task == TASK_CLF:
            p["class_weight"] = "balanced"
        p.update(params or {})
        cls = LGBMClassifier if task == TASK_CLF else LGBMRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }


class CatBoostWrapper(BaseModelWrapper):
    name = "catboost"
    task_types = (TASK_CLF, TASK_REG)
    is_tree_based = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        p = {"random_seed": seed, "verbose": 0, "allow_writing_files": False}
        if class_weight and task == TASK_CLF:
            p["auto_class_weights"] = "Balanced"
        p.update(params or {})
        cls = CatBoostClassifier if task == TASK_CLF else CatBoostRegressor
        return cls(**p)

    def optuna_search_space(self, trial):
        return {
            "iterations": trial.suggest_int("iterations", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }


class SVMWrapper(BaseModelWrapper):
    name = "svm"
    task_types = (TASK_CLF, TASK_REG)
    supports_class_weight = True

    def build(self, params=None, seed=42, class_weight=False, task=TASK_CLF):
        if task == TASK_CLF:
            p = {"probability": True, "random_state": seed,
                 "class_weight": "balanced" if class_weight else None}
            p.update(params or {})
            return SVC(**p)
        p = {}
        p.update(params or {})
        return SVR(**p)

    def optuna_search_space(self, trial):
        return {
            "C": trial.suggest_float("C", 1e-2, 10.0, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }


MODEL_REGISTRY: dict[str, BaseModelWrapper] = {
    w.name: w for w in [
        LogisticRegressionWrapper(),
        LinearRegressionWrapper(),
        RandomForestWrapper(),
        ExtraTreesWrapper(),
        GradientBoostingWrapper(),
        XGBoostWrapper(),
        LightGBMWrapper(),
        CatBoostWrapper(),
        SVMWrapper(),
    ]
}


def get_applicable_models(task: str, requested: Optional[list[str]] = None) -> dict[str, BaseModelWrapper]:
    """Filter registry by task type and (optionally) a requested name list.
    'all' expands to every applicable model."""
    applicable = {n: w for n, w in MODEL_REGISTRY.items() if task in w.task_types}
    if not requested or requested == ["all"] or "all" in (requested or []):
        return applicable
    unknown = set(requested) - set(applicable)
    if unknown:
        # surface requested-but-inapplicable vs unknown distinctly
        truly_unknown = set(requested) - set(MODEL_REGISTRY)
        if truly_unknown:
            raise KeyError(f"Unknown models requested: {sorted(truly_unknown)}. "
                           f"Available: {sorted(MODEL_REGISTRY)}")
        raise KeyError(f"Models {sorted(unknown)} are not applicable to task '{task}'. "
                       f"Applicable: {sorted(applicable)}")
    return {n: applicable[n] for n in requested}
