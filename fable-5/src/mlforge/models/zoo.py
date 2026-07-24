"""Model zoo: all built-in model wrappers with Optuna search spaces.

Classification: logistic_regression, random_forest, extra_trees,
gradient_boosting, svm, xgboost, lightgbm, catboost.
Regression: linear_regression, ridge, random_forest, extra_trees,
gradient_boosting, svm, xgboost, lightgbm, catboost.
"""

from __future__ import annotations

from typing import Any

from mlforge.models.registry import N_JOBS, ModelRegistry, ModelWrapper

BOTH = ("classification", "regression")
CLF = ("classification",)
REG = ("regression",)


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------


@ModelRegistry.register
class LogisticRegressionWrapper(ModelWrapper):
    key = "logistic_regression"
    name = "Logistic Regression"
    task_types = CLF
    supports_class_weight = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(
            random_state=seed,
            max_iter=2000,
            class_weight="balanced" if class_weights else None,
            **params,
        )

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"]),
        }


@ModelRegistry.register
class LinearRegressionWrapper(ModelWrapper):
    key = "linear_regression"
    name = "Linear Regression"
    task_types = REG

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        from sklearn.linear_model import LinearRegression

        return LinearRegression(**params)

    def search_space(self, trial) -> dict[str, Any]:
        return {"fit_intercept": trial.suggest_categorical("fit_intercept", [True, False])}


@ModelRegistry.register
class RidgeWrapper(ModelWrapper):
    key = "ridge"
    name = "Ridge Regression"
    task_types = REG

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        from sklearn.linear_model import Ridge

        return Ridge(random_state=seed, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}


# ---------------------------------------------------------------------------
# sklearn ensembles
# ---------------------------------------------------------------------------


@ModelRegistry.register
class RandomForestWrapper(ModelWrapper):
    key = "random_forest"
    name = "Random Forest"
    task_types = BOTH
    supports_class_weight = True
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(
                random_state=seed,
                n_jobs=N_JOBS,
                class_weight="balanced" if class_weights else None,
                **params,
            )
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(random_state=seed, n_jobs=N_JOBS, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }

    def default_params(self) -> dict[str, Any]:
        return {"n_estimators": 300}


@ModelRegistry.register
class ExtraTreesWrapper(ModelWrapper):
    key = "extra_trees"
    name = "Extra Trees"
    task_types = BOTH
    supports_class_weight = True
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from sklearn.ensemble import ExtraTreesClassifier

            return ExtraTreesClassifier(
                random_state=seed,
                n_jobs=N_JOBS,
                class_weight="balanced" if class_weights else None,
                **params,
            )
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(random_state=seed, n_jobs=N_JOBS, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }

    def default_params(self) -> dict[str, Any]:
        return {"n_estimators": 300}


@ModelRegistry.register
class GradientBoostingWrapper(ModelWrapper):
    key = "gradient_boosting"
    name = "Gradient Boosting (sklearn)"
    task_types = BOTH
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from sklearn.ensemble import GradientBoostingClassifier

            return GradientBoostingClassifier(random_state=seed, **params)
        from sklearn.ensemble import GradientBoostingRegressor

        return GradientBoostingRegressor(random_state=seed, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }


# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------


@ModelRegistry.register
class SVMWrapper(ModelWrapper):
    key = "svm"
    name = "Support Vector Machine"
    task_types = BOTH
    supports_class_weight = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from sklearn.svm import SVC

            return SVC(
                random_state=seed,
                probability=True,
                class_weight="balanced" if class_weights else None,
                **params,
            )
        from sklearn.svm import SVR

        return SVR(**params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "C": trial.suggest_float("C", 0.1, 100.0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }


# ---------------------------------------------------------------------------
# Gradient boosting libraries
# ---------------------------------------------------------------------------


@ModelRegistry.register
class XGBoostWrapper(ModelWrapper):
    key = "xgboost"
    name = "XGBoost"
    task_types = BOTH
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from xgboost import XGBClassifier

            return XGBClassifier(
                random_state=seed,
                n_jobs=N_JOBS,
                verbosity=0,
                eval_metric="logloss",
                **params,
            )
        from xgboost import XGBRegressor

        return XGBRegressor(random_state=seed, n_jobs=N_JOBS, verbosity=0, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    def default_params(self) -> dict[str, Any]:
        return {"n_estimators": 300}


@ModelRegistry.register
class LightGBMWrapper(ModelWrapper):
    key = "lightgbm"
    name = "LightGBM"
    task_types = BOTH
    supports_class_weight = True
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        if self.task_type == "classification":
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                random_state=seed,
                n_jobs=N_JOBS,
                verbosity=-1,
                class_weight="balanced" if class_weights else None,
                **params,
            )
        from lightgbm import LGBMRegressor

        return LGBMRegressor(random_state=seed, n_jobs=N_JOBS, verbosity=-1, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    def default_params(self) -> dict[str, Any]:
        return {"n_estimators": 300}


@ModelRegistry.register
class CatBoostWrapper(ModelWrapper):
    key = "catboost"
    name = "CatBoost"
    task_types = BOTH
    supports_class_weight = True
    is_tree_based = True

    def build(self, params: dict[str, Any], seed: int, class_weights: bool = False):
        common = dict(
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=N_JOBS,
        )
        if self.task_type == "classification":
            from catboost import CatBoostClassifier

            return CatBoostClassifier(
                auto_class_weights="Balanced" if class_weights else None,
                **common,
                **params,
            )
        from catboost import CatBoostRegressor

        return CatBoostRegressor(**common, **params)

    def search_space(self, trial) -> dict[str, Any]:
        return {
            "iterations": trial.suggest_int("iterations", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        }

    def default_params(self) -> dict[str, Any]:
        return {"iterations": 300}
