"""Trainer: orchestrates split -> per-model Optuna HPO with k-fold CV ->
leaderboard -> best-model refit.

Determinism: the global seed drives the splits, the Optuna TPE sampler and
every model's random_state, so two runs with the same config are identical.
Leakage prevention: the preprocessor lives INSIDE the pipeline that is
cross-validated, so it is only ever fit on training folds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from mlforge.core.config import MLForgeConfig
from mlforge.core.logging import get_logger
from mlforge.core.seed import set_global_seed
from mlforge.data.profiler import DatasetProfile
from mlforge.models.registry import ModelRegistry, ModelWrapper
from mlforge.preprocessing import build_preprocessor

logger = get_logger("training.trainer")

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TrainingResult:
    """Everything produced by a training run."""

    leaderboard: pd.DataFrame
    best_model_key: str
    best_pipeline: Pipeline
    best_params: dict[str, Any]
    scoring: str
    splits: dict[str, Any]
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: list[str] = field(default_factory=list)
    training_stats: dict[str, Any] = field(default_factory=dict)


def _default_scoring(profile: DatasetProfile) -> str:
    if profile.is_classification:
        return "roc_auc" if (profile.n_classes or 2) == 2 else "f1_weighted"
    return "r2"


class Trainer:
    """Config-driven training orchestrator."""

    def __init__(self, config: MLForgeConfig, profile: DatasetProfile) -> None:
        self.config = config
        self.profile = profile
        self.seed = config.seed

    # ------------------------------------------------------------------
    def split(self, df: pd.DataFrame):
        """Train/val/test split (stratified for classification when enabled)."""
        cfg = self.config.split
        target = self.profile.target
        data = df.dropna(subset=[target]).reset_index(drop=True)
        X = data.drop(columns=[target])
        y = data[target]
        if self.profile.is_classification and not pd.api.types.is_numeric_dtype(y):
            y = y.astype("category").cat.codes

        stratify = y if (cfg.stratify and self.profile.is_classification) else None
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=cfg.test_size, random_state=self.seed, stratify=stratify
        )
        if cfg.val_size > 0:
            rel_val = cfg.val_size / (1.0 - cfg.test_size)
            strat2 = y_trainval if stratify is not None else None
            X_train, X_val, y_train, y_val = train_test_split(
                X_trainval,
                y_trainval,
                test_size=rel_val,
                random_state=self.seed,
                stratify=strat2,
            )
        else:
            X_train, y_train = X_trainval, y_trainval
            X_val = X.iloc[0:0]
            y_val = y.iloc[0:0]
        logger.info(
            "Split: train=%d val=%d test=%d (stratified=%s)",
            len(X_train),
            len(X_val),
            len(X_test),
            stratify is not None,
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    # ------------------------------------------------------------------
    def _make_pipeline(self, wrapper: ModelWrapper, params: dict[str, Any]) -> Pipeline:
        preprocessor = build_preprocessor(self.profile, self.config.features)
        use_cw = (
            self.profile.is_classification
            and self.config.imbalance.class_weights
            and wrapper.supports_class_weight
        )
        estimator = wrapper.build(params, seed=self.seed, class_weights=use_cw)

        if self.profile.is_classification and self.config.imbalance.smote:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline

            return ImbPipeline(
                [
                    ("preprocess", preprocessor),
                    (
                        "smote",
                        SMOTE(
                            random_state=self.seed,
                            k_neighbors=self.config.imbalance.smote_k_neighbors,
                        ),
                    ),
                    ("model", estimator),
                ]
            )
        return Pipeline([("preprocess", preprocessor), ("model", estimator)])

    # ------------------------------------------------------------------
    def _cv(self):
        folds = self.config.hpo.cv_folds
        if self.profile.is_classification:
            return StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.seed)
        return KFold(n_splits=folds, shuffle=True, random_state=self.seed)

    # ------------------------------------------------------------------
    def _tune_model(
        self, key: str, wrapper: ModelWrapper, X, y, scoring: str
    ) -> tuple[dict[str, Any], float, int]:
        """Optuna HPO for one model. Returns (best_params, best_cv_score, n_trials)."""
        hpo = self.config.hpo
        cv = self._cv()

        if not hpo.enabled:
            params = wrapper.default_params()
            pipe = self._make_pipeline(wrapper, params)
            scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
            return params, float(np.mean(scores)), 0

        def objective(trial: optuna.Trial) -> float:
            params = wrapper.search_space(trial)
            pipe = self._make_pipeline(wrapper, params)
            scores = cross_val_score(
                pipe, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
            )
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(
            objective,
            n_trials=hpo.n_trials,
            timeout=hpo.timeout_seconds,
            show_progress_bar=False,
        )
        return study.best_params, float(study.best_value), len(study.trials)

    # ------------------------------------------------------------------
    def train(self, df: pd.DataFrame) -> TrainingResult:
        set_global_seed(self.seed)
        scoring = self.config.hpo.scoring or _default_scoring(self.profile)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split(df)

        models = ModelRegistry.get_models(
            self.profile.task_type,
            include=self.config.models.include or None,
            exclude=self.config.models.exclude or None,
        )
        if not models:
            raise ValueError("No models selected — check models.include/exclude in config")

        rows = []
        best_pipelines: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
        for key, wrapper in models.items():
            t0 = time.time()
            logger.info("Tuning %s (%s trials budget)...", key, self.config.hpo.n_trials)
            try:
                params, cv_score, n_trials = self._tune_model(
                    key, wrapper, X_train, y_train, scoring
                )
            except Exception as exc:
                logger.error("Model %s failed during HPO: %s — skipping", key, exc)
                continue
            elapsed = time.time() - t0
            pipe = self._make_pipeline(wrapper, params)
            best_pipelines[key] = (pipe, params)
            rows.append(
                {
                    "model": key,
                    f"cv_{scoring}": round(cv_score, 6),
                    "n_trials": n_trials,
                    "tuning_seconds": round(elapsed, 2),
                    "best_params": str(params),
                }
            )
            logger.info("%s: cv_%s=%.4f (%.1fs)", key, scoring, cv_score, elapsed)

        if not rows:
            raise RuntimeError("All models failed during HPO")

        leaderboard = (
            pd.DataFrame(rows)
            .sort_values(f"cv_{scoring}", ascending=False)
            .reset_index(drop=True)
        )
        best_key = leaderboard.iloc[0]["model"]
        best_pipe, best_params = best_pipelines[best_key]

        # Refit best model on train+val
        X_fit = pd.concat([X_train, X_val], axis=0)
        y_fit = pd.concat([y_train, y_val], axis=0)
        best_pipe = clone(best_pipe)
        best_pipe.fit(X_fit, y_fit)
        logger.info("Best model: %s (refit on %d rows)", best_key, len(X_fit))

        try:
            feature_names = list(best_pipe.named_steps["preprocess"].get_feature_names_out())
        except Exception:
            feature_names = []

        stats = {
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
            "n_models": len(rows),
            "scoring": scoring,
            "seed": self.seed,
            "task_type": self.profile.task_type,
            "hpo_n_trials": self.config.hpo.n_trials,
            "hpo_enabled": self.config.hpo.enabled,
        }
        return TrainingResult(
            leaderboard=leaderboard,
            best_model_key=best_key,
            best_pipeline=best_pipe,
            best_params=best_params,
            scoring=scoring,
            splits={"test_size": self.config.split.test_size, "val_size": self.config.split.val_size},
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            feature_names=feature_names,
            training_stats=stats,
        )
