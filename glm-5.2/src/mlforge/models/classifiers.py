"""Classifier model wrappers for mlforge.

Wraps 8 classifiers: LogisticRegression, RandomForest, XGBoost, LightGBM,
CatBoost, ExtraTrees, GradientBoosting, SVM.
"""

from __future__ import annotations

from typing import Any, Dict

from .base import ModelWrapper


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------


class LogisticRegressionWrapper(ModelWrapper):
    name = "logistic_regression"
    supported_tasks = {"classification"}

    def _default_params(self) -> Dict[str, Any]:
        return {"C": 1.0, "max_iter": 1000, "random_state": 42, "n_jobs": -1}

    def _build_estimator(self):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**self.params)


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------


class RandomForestWrapper(ModelWrapper):
    name = "random_forest"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {"n_estimators": 200, "max_depth": None, "random_state": 42, "n_jobs": -1}

    def _build_estimator(self):
        if self.task == "regression":
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(**self.params)
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**self.params)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


class XGBoostWrapper(ModelWrapper):
    name = "xgboost"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
            "tree_method": "hist",
        }

    def _build_estimator(self):
        if self.task == "regression":
            from xgboost import XGBRegressor

            return XGBRegressor(**self.params)
        from xgboost import XGBClassifier

        return XGBClassifier(**self.params)


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------


class LightGBMWrapper(ModelWrapper):
    name = "lightgbm"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {
            "n_estimators": 200,
            "max_depth": -1,
            "learning_rate": 0.1,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }

    def _build_estimator(self):
        if self.task == "regression":
            from lightgbm import LGBMRegressor

            return LGBMRegressor(**self.params)
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**self.params)


# ---------------------------------------------------------------------------
# CatBoost
# ---------------------------------------------------------------------------


class CatBoostWrapper(ModelWrapper):
    name = "catboost"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {
            "iterations": 200,
            "depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
            "verbose": 0,
            "allow_writing_files": False,
        }

    def _build_estimator(self):
        if self.task == "regression":
            from catboost import CatBoostRegressor

            return CatBoostRegressor(**self.params)
        from catboost import CatBoostClassifier

        return CatBoostClassifier(**self.params)


# ---------------------------------------------------------------------------
# Extra Trees
# ---------------------------------------------------------------------------


class ExtraTreesWrapper(ModelWrapper):
    name = "extra_trees"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {"n_estimators": 200, "max_depth": None, "random_state": 42, "n_jobs": -1}

    def _build_estimator(self):
        if self.task == "regression":
            from sklearn.ensemble import ExtraTreesRegressor

            return ExtraTreesRegressor(**self.params)
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(**self.params)


# ---------------------------------------------------------------------------
# Gradient Boosting (sklearn)
# ---------------------------------------------------------------------------


class GradientBoostingWrapper(ModelWrapper):
    name = "gradient_boosting"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1, "random_state": 42}

    def _build_estimator(self):
        if self.task == "regression":
            from sklearn.ensemble import GradientBoostingRegressor

            return GradientBoostingRegressor(**self.params)
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(**self.params)


# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------


class SVMWrapper(ModelWrapper):
    name = "svm"
    supported_tasks = {"classification", "regression"}

    def _default_params(self) -> Dict[str, Any]:
        return {"C": 1.0, "kernel": "rbf", "probability": True, "random_state": 42}

    def _build_estimator(self):
        if self.task == "regression":
            from sklearn.svm import SVR

            params = {k: v for k, v in self.params.items() if k not in ("probability", "random_state")}
            return SVR(**params)
        from sklearn.svm import SVC

        return SVC(**self.params)


__all__ = [
    "LogisticRegressionWrapper",
    "RandomForestWrapper",
    "XGBoostWrapper",
    "LightGBMWrapper",
    "CatBoostWrapper",
    "ExtraTreesWrapper",
    "GradientBoostingWrapper",
    "SVMWrapper",
]
