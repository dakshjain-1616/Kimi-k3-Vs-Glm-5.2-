"""Optuna-based hyperparameter optimization for mlforge."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import optuna
from sklearn.model_selection import cross_val_score

from ..config import TuningConfig
from ..models.factory import ModelFactory
from ..utils import get_logger, set_seed
from .search_space import get_search_space, has_search_space

logger = get_logger("tuning.optuna")

# Silence Optuna's verbose logging.
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TuneResult:
    """Result of an HPO run."""

    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    n_trials: int
    study: Optional[optuna.Study] = None
    all_params: list = field(default_factory=list)


class OptunaTuner:
    """Hyperparameter optimizer using Optuna.

    Parameters
    ----------
    config : TuningConfig
        Configuration for the tuning process (n_trials, timeout, sampler, etc.).
    """

    def __init__(self, config: Optional[TuningConfig] = None):
        self.config = config or TuningConfig()

    # ------------------------------------------------------------------
    def tune(
        self,
        model_name: str,
        X,
        y,
        task: str = "classification",
        scoring: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> TuneResult:
        """Tune *model_name* on *(X, y)* and return the best params + score.

        Parameters
        ----------
        model_name : str
            Registered model name.
        X, y : array-like
            Training data (already preprocessed).
        task : str
            ``"classification"`` or ``"regression"``.
        scoring : str, optional
            Scikit-learn scorer. If None, uses config or auto-selects.
        extra_params : dict, optional
            Extra fixed params merged into every trial's params.

        Returns
        -------
        TuneResult
        """
        if not has_search_space(model_name):
            logger.warning("No search space for '%s'; using default params.", model_name)
            wrapper = ModelFactory.create(model_name, task, extra_params or {})
            score = self._cv_score(wrapper, X, y, scoring)
            return TuneResult(model_name, wrapper.get_params(), score, 0)

        cfg = self.config
        direction = self._resolve_direction(task, scoring)
        sampler = self._build_sampler(cfg.sampler)
        study = optuna.create_study(direction=direction, sampler=sampler)
        search_fn = get_search_space(model_name)

        def objective(trial: optuna.Trial) -> float:
            params = search_fn(trial)
            if extra_params:
                params.update(extra_params)
            try:
                wrapper = ModelFactory.create(model_name, task, params)
                return self._cv_score(wrapper, X, y, scoring)
            except Exception as exc:
                logger.debug("Trial failed: %s", exc)
                return -1e9 if direction == "maximize" else 1e9

        study.optimize(
            objective,
            n_trials=cfg.n_trials,
            timeout=cfg.timeout,
            show_progress_bar=False,
            catch=(Exception,),
        )

        best = study.best_trial
        result = TuneResult(
            model_name=model_name,
            best_params=best.params,
            best_score=best.value,
            n_trials=len(study.trials),
            study=study,
            all_params=[t.params for t in study.trials],
        )
        logger.info(
            "Tuned %s: best_score=%.4f (n_trials=%d, params=%s)",
            model_name, best.value, len(study.trials), best.params,
        )
        return result

    # ------------------------------------------------------------------
    def _cv_score(self, wrapper, X, y, scoring: Optional[str]) -> float:
        """Run cross-validation and return the mean score."""
        cfg = self.config
        score = scoring or cfg.scoring or self._auto_scoring(wrapper.task)
        cv = min(cfg.cv_folds, max(2, min(np.unique(y, return_counts=True)[1])))
        scores = cross_val_score(
            wrapper.estimator, X, y, cv=cv, scoring=score, n_jobs=-1, error_score="raise"
        )
        return float(np.mean(scores))

    @staticmethod
    def _auto_scoring(task: str) -> str:
        if task == "classification":
            return "f1"
        return "neg_root_mean_squared_error"

    def _resolve_direction(self, task: str, scoring: Optional[str]) -> str:
        """Determine optimization direction (maximize/minimize)."""
        if self.config.direction != "auto":
            return self.config.direction
        score = scoring or self.config.scoring or self._auto_scoring(task)
        # Metrics starting with "neg_" are maximized (less negative = better).
        if score.startswith("neg_") or score in (
            "accuracy", "f1", "precision", "recall", "roc_auc", "r2",
            "f1_macro", "f1_weighted", "average_precision",
        ):
            return "maximize"
        return "minimize"

    @staticmethod
    def _build_sampler(name: str):
        if name == "tpe":
            return optuna.samplers.TPESampler(seed=42)
        if name == "random":
            return optuna.samplers.RandomSampler(seed=42)
        if name == "cmaes":
            return optuna.samplers.CMAESSampler(seed=42)
        logger.warning("Unknown sampler '%s'; defaulting to TPE.", name)
        return optuna.samplers.TPESampler(seed=42)


__all__ = ["TuneResult", "OptunaTuner"]
