"""Pipeline orchestrator for mlforge — end-to-end ML workflow automation.

The :class:`MLForgePipeline` orchestrates the full workflow:

    load → detect → validate → EDA → clean → engineer features → split →
    select models → tune → CV → compare → evaluate → explain → persist → track

Each stage calls the appropriate module. Stages are configurable via
:class:`~mlforge.config.PipelineConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .config import MLForgeConfig, load_config
from .utils import get_logger, save_json, set_seed, setup_logging, Timer

logger = get_logger("pipeline")

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class ModelResult:
    """Result for a single model in the pipeline."""

    model_name: str
    best_params: Dict[str, Any] = field(default_factory=dict)
    cv_score: float = 0.0
    test_metrics: Dict[str, float] = field(default_factory=dict)
    report: Any = None  # ClassifierReport or RegressorReport
    pipeline: Any = None  # full sklearn Pipeline (preprocessor + model)
    model_id: Optional[str] = None
    plots: Dict[str, str] = field(default_factory=dict)
    shap_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineReport:
    """Final report summarizing the entire pipeline run."""

    task_type: str = "classification"
    target: Optional[str] = None
    n_samples: int = 0
    n_features: int = 0
    detection: Dict[str, Any] = field(default_factory=dict)
    validation: Dict[str, Any] = field(default_factory=dict)
    cleaning: Dict[str, Any] = field(default_factory=dict)
    split: Dict[str, Any] = field(default_factory=dict)
    feature_info: Dict[str, Any] = field(default_factory=dict)
    model_results: List[ModelResult] = field(default_factory=list)
    best_model: Optional[str] = None
    best_score: float = 0.0
    artifacts: Dict[str, str] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_type": self.task_type,
            "target": self.target,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "detection": self.detection,
            "validation": self.validation,
            "cleaning": self.cleaning,
            "split": self.split,
            "feature_info": self.feature_info,
            "model_results": [
                {
                    "model_name": r.model_name,
                    "best_params": r.best_params,
                    "cv_score": r.cv_score,
                    "test_metrics": r.test_metrics,
                    "model_id": r.model_id,
                    "plots": r.plots,
                }
                for r in self.model_results
            ],
            "best_model": self.best_model,
            "best_score": self.best_score,
            "artifacts": self.artifacts,
            "elapsed_seconds": self.elapsed_seconds,
        }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class MLForgePipeline:
    """Orchestrate the full mlforge ML workflow.

    Parameters
    ----------
    config : MLForgeConfig or path-like
        A typed config object or a path to a YAML config file.
    """

    def __init__(self, config: Union[MLForgeConfig, PathLike] = None):
        if isinstance(config, (str, Path)):
            config = load_config(config)
        elif config is None:
            config = MLForgeConfig()
        self.config = config
        self.report = PipelineReport()
        self._detection = None
        self._feature_engineer = None
        self._split = None
        self._cleaner = None

    # ------------------------------------------------------------------
    def run(self, df: Optional[pd.DataFrame] = None) -> PipelineReport:
        """Run the full pipeline.

        If *df* is None, the dataset is loaded from ``config.data.path``.
        """
        cfg = self.config
        set_seed(cfg.seed)
        setup_logging(level=cfg.log_level, log_file=cfg.log_file)

        import time as _time

        _t0 = _time.perf_counter()
        logger.info("=" * 60)
        logger.info("mlforge pipeline starting")
        logger.info("=" * 60)

        # --- Load ---
        if df is None:
            from .data.loader import load_data

            df = load_data(cfg.data.path, format=cfg.data.format, target=cfg.data.target)
        self.report.n_samples = len(df)
        logger.info("Loaded dataset: %s", df.shape)

        # --- Detect ---
        self._stage_detect(df)

        # --- Validate ---
        if cfg.pipeline.validate:
            self._stage_validate(df)

        # --- EDA ---
        if cfg.pipeline.eda:
            self._stage_eda(df)

        # --- Clean ---
        if cfg.pipeline.clean:
            df = self._stage_clean(df)

        # --- Split ---
        if cfg.pipeline.split:
            self._stage_split(df)
        else:
            # No split — use full data as train+test.
            target = self.report.target
            X = df.drop(columns=[target]) if target in df.columns else df
            y = df[target] if target in df.columns else df.iloc[:, -1]

            class _DummySplit:
                X_train = X_val = X_test = X
                y_train = y_val = y_test = y
                train_size = val_size = test_size = len(df)
                stratified = False
            self._split = _DummySplit()

        # --- Engineer features ---
        if cfg.pipeline.engineer:
            self._stage_engineer()

        # --- Model selection + tuning + evaluation ---
        self._stage_modeling()

        # --- Report ---
        self.report.elapsed_seconds = _time.perf_counter() - _t0
        self._write_report()
        logger.info("=" * 60)
        logger.info("mlforge pipeline complete in %.1fs", self.report.elapsed_seconds)
        logger.info("Best model: %s (score=%.4f)", self.report.best_model, self.report.best_score)
        logger.info("=" * 60)
        return self.report

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def _stage_detect(self, df: pd.DataFrame) -> None:
        """Detect column types and task type."""
        from .data.detector import ColumnDetector, TaskDetector

        cfg = self.config
        target = cfg.data.target
        detector = ColumnDetector()
        self._detection = detector.detect(df, target=target)

        # Auto-detect target if not specified.
        if target is None:
            target = df.columns[-1]
        self.report.target = target

        # Detect task type.
        task = cfg.data.task
        if task == "auto":
            task = TaskDetector().detect(df, target)
        self.report.task_type = task
        self.report.n_features = len(df.columns) - 1
        self.report.detection = {
            "numerical": self._detection.numerical,
            "categorical": self._detection.categorical,
            "boolean": self._detection.boolean,
            "datetime": self._detection.datetime,
            "target": target,
            "task": task,
        }
        logger.info("Detection: task=%s, target=%s", task, target)
        logger.info(self._detection.summary())

    def _stage_validate(self, df: pd.DataFrame) -> None:
        """Validate data quality."""
        from .data.validator import DataValidator

        cfg = self.config
        validator = DataValidator(
            max_missing_ratio=cfg.data.max_missing_ratio,
            min_unique_ratio=cfg.data.min_unique_ratio,
        )
        report = validator.validate(df, detection=self._detection, target=self.report.target)
        self.report.validation = {
            "passed": report.passed,
            "n_errors": len(report.errors),
            "n_warnings": len(report.warnings),
            "summary": report.summary(),
        }
        logger.info("Validation: %s", "passed" if report.passed else "issues found")
        if report.warnings:
            for w in report.warnings[:5]:
                logger.warning("  %s", w.message)

    def _stage_eda(self, df: pd.DataFrame) -> None:
        """Generate EDA report."""
        from .data.eda import EDAReport

        cfg = self.config
        report_dir = Path(cfg.evaluation.report_dir) / "eda"
        eda = EDAReport(report_dir=report_dir)
        eda.generate(df, detection=self._detection, target=self.report.target, task=self.report.task_type)
        self.report.artifacts["eda_report"] = str(report_dir / "eda_report.md")
        logger.info("EDA report saved to %s", report_dir)

    def _stage_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean data (missing values, outliers, duplicates)."""
        from .data.cleaner import DataCleaner

        cfg = self.config
        cleaner = DataCleaner(
            missing_strategy=cfg.data.missing_strategy,
            outlier_strategy=cfg.data.outlier_strategy,
            remove_duplicates=cfg.data.remove_duplicates,
        )
        df_clean = cleaner.fit_transform(df, detection=self._detection)
        self._cleaner = cleaner
        rpt = cleaner.report
        self.report.cleaning = {
            "missing_imputed": rpt.missing_imputed,
            "outliers_handled": rpt.outliers_handled,
            "duplicates_removed": rpt.duplicates_removed,
            "rows_before": rpt.rows_before,
            "rows_after": rpt.rows_after,
        }
        logger.info("Cleaning: %d → %d rows", rpt.rows_before, rpt.rows_after)
        return df_clean

    def _stage_split(self, df: pd.DataFrame) -> None:
        """Split data into train/val/test."""
        from .data.splitter import DataSplitter

        cfg = self.config
        target = self.report.target
        X = df.drop(columns=[target])
        y = df[target]
        splitter = DataSplitter(
            test_size=cfg.data.test_size,
            val_size=cfg.data.val_size,
            random_state=cfg.data.random_state,
            stratify=cfg.data.stratify,
        )
        self._split = splitter.split(X, y, task=self.report.task_type)
        self.report.split = {
            "train_size": self._split.train_size,
            "val_size": self._split.val_size,
            "test_size": self._split.test_size,
            "stratified": self._split.stratified,
        }
        logger.info("Split: train=%d, val=%d, test=%d",
                     self._split.train_size, self._split.val_size, self._split.test_size)

    def _stage_engineer(self) -> None:
        """Build and fit the feature engineering pipeline."""
        from .features.engine import FeatureEngineer

        cfg = self.config
        fe = FeatureEngineer(config=cfg.features, task=self.report.task_type)
        fe.fit(self._split.X_train, self._split.y_train, detection=self._detection)
        self._feature_engineer = fe
        self.report.feature_info = {
            "numerical_cols": fe.info_.numerical_cols,
            "categorical_cols": fe.info_.categorical_cols,
            "boolean_cols": fe.info_.boolean_cols,
            "encoders": fe.info_.encoders,
            "scaler": fe.info_.scaler,
            "selector": fe.info_.selector,
            "n_features_in": fe.info_.n_features_in,
            "n_features_out": fe.info_.n_features_out,
            "feature_names": fe.info_.feature_names,
        }
        logger.info("Feature engineering: %d → %d features",
                     fe.info_.n_features_in, fe.info_.n_features_out)

    def _stage_modeling(self) -> None:
        """Select, tune, evaluate, explain, and persist models."""
        cfg = self.config
        task = self.report.task_type
        model_names = cfg.models.models

        # Transform data through feature pipeline.
        if self._feature_engineer is not None:
            X_train = self._feature_engineer.transform(self._split.X_train)
            X_test = self._feature_engineer.transform(self._split.X_test)
        else:
            X_train = self._split.X_train.values
            X_test = self._split.X_test.values
        y_train = self._split.y_train
        y_test = self._split.y_test

        # Tracking.
        tracker = None
        if cfg.pipeline.track and cfg.tracking.enabled:
            from .tracking.mlflow_tracker import MLflowTracker

            tracker = MLflowTracker(cfg.tracking)
            tracker.start_run(run_name=f"mlforge_{task}")

        results: List[ModelResult] = []
        for name in model_names:
            logger.info("-" * 40)
            logger.info("Processing model: %s", name)
            result = self._process_model(
                name, X_train, y_train, X_test, y_test, tracker
            )
            results.append(result)

        if tracker is not None:
            tracker.end_run()

        self.report.model_results = results

        # Determine best model.
        scoring = cfg.tuning.scoring or ("f1" if task == "classification" else "neg_root_mean_squared_error")
        self._select_best_model(scoring)

    def _process_model(
        self,
        name: str,
        X_train,
        y_train,
        X_test,
        y_test,
        tracker,
    ) -> ModelResult:
        """Process a single model: tune → train → evaluate → explain → persist."""
        cfg = self.config
        task = self.report.task_type
        result = ModelResult(model_name=name)

        # --- Tune ---
        best_params = {}
        cv_score = 0.0
        if cfg.pipeline.tune and cfg.tuning.enabled:
            from .tuning.optuna_tuner import OptunaTuner

            tuner = OptunaTuner(cfg.tuning)
            scoring = cfg.tuning.scoring or ("f1" if task == "classification" else "neg_root_mean_squared_error")
            tune_res = tuner.tune(name, X_train, y_train, task=task, scoring=scoring)
            best_params = tune_res.best_params
            cv_score = tune_res.best_score
            result.best_params = best_params
            result.cv_score = cv_score
            logger.info("Tuned %s: cv_score=%.4f, params=%s", name, cv_score, best_params)
        else:
            # Quick CV with default params.
            from .models.factory import ModelFactory
            from sklearn.model_selection import cross_val_score

            wrapper = ModelFactory.create(name, task, {})
            scoring = cfg.tuning.scoring or ("f1" if task == "classification" else "neg_root_mean_squared_error")
            scores = cross_val_score(wrapper.estimator, X_train, y_train, cv=min(cfg.tuning.cv_folds, 3), scoring=scoring)
            cv_score = float(np.mean(scores))
            result.cv_score = cv_score

        # --- Train final model ---
        from .models.factory import ModelFactory

        wrapper = ModelFactory.create(name, task, best_params)
        wrapper.fit(X_train, y_train)

        # Build full pipeline (preprocessor + model).
        full_pipeline = self._build_full_pipeline(wrapper)

        # --- Evaluate ---
        if cfg.pipeline.evaluate:
            report = self._evaluate_model(wrapper, X_test, y_test, name)
            result.report = report
            result.test_metrics = report.metrics
            result.plots = report.plots

        # --- Explain ---
        if cfg.pipeline.explain and cfg.explainability.enabled:
            shap_info = self._explain_model(wrapper, X_test, name)
            result.shap_info = shap_info

        # --- Persist ---
        if cfg.pipeline.persist and cfg.persistence.enabled:
            model_id = self._persist_model(full_pipeline, result)
            result.model_id = model_id
            result.pipeline = full_pipeline

        # --- Track ---
        if tracker is not None:
            self._track_model(tracker, result)

        return result

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _build_full_pipeline(self, wrapper):
        """Build a full sklearn Pipeline combining preprocessor + model."""
        from sklearn.pipeline import Pipeline

        steps = []
        if self._feature_engineer is not None and self._feature_engineer.pipeline_ is not None:
            steps.append(("preprocess", self._feature_engineer.pipeline_))
        steps.append(("model", wrapper.estimator))
        return Pipeline(steps)

    def _evaluate_model(self, wrapper, X_test, y_test, name: str):
        """Evaluate model and return a report object."""
        cfg = self.config
        report_dir = Path(cfg.evaluation.report_dir) / "evaluation"
        if self.report.task_type == "classification":
            from .evaluation.classifier_eval import ClassifierEvaluator

            evaluator = ClassifierEvaluator(report_dir=report_dir, plots=cfg.evaluation.plots)
            avg = "binary" if y_test.nunique() <= 2 else "macro"
            return evaluator.evaluate(wrapper, X_test, y_test, model_name=name, average=avg)
        else:
            from .evaluation.regressor_eval import RegressorEvaluator

            evaluator = RegressorEvaluator(report_dir=report_dir, plots=cfg.evaluation.plots)
            return evaluator.evaluate(wrapper, X_test, y_test, model_name=name)

    def _explain_model(self, wrapper, X_test, name: str) -> Dict[str, Any]:
        """Generate SHAP + permutation importance explanations."""
        cfg = self.config
        info: Dict[str, Any] = {}
        report_dir = Path(cfg.evaluation.report_dir) / "explainability"

        if cfg.explainability.shap:
            try:
                from .explainability.shap_explainer import SHAPExplainer

                explainer = SHAPExplainer(
                    report_dir=report_dir,
                    max_display=cfg.explainability.max_display,
                    n_samples=cfg.explainability.n_samples,
                )
                feature_names = self._feature_engineer.info_.feature_names if self._feature_engineer else None
                shap_result = explainer.explain(wrapper, X_test, feature_names=feature_names, model_name=name)
                info["shap"] = {
                    "explainer_type": shap_result.get("explainer_type"),
                    "plots": shap_result.get("plots", {}),
                }
            except Exception as exc:
                logger.warning("SHAP failed for %s: %s", name, exc)
                info["shap"] = {"error": str(exc)}

        if cfg.explainability.permutation:
            try:
                from .explainability.importance import FeatureImportance

                fi = FeatureImportance(report_dir=report_dir)
                feature_names = self._feature_engineer.info_.feature_names if self._feature_engineer else None
                perm_imp = fi.permutation_importance(wrapper, X_test, self._split.y_test, feature_names=feature_names)
                native_imp = fi.native_importance(wrapper, feature_names=feature_names)
                fi.plot_importance(perm_imp, model_name=name, title="Permutation Importance", filename=f"permutation_importance_{name}")
                fi.plot_importance(native_imp, model_name=name, title="Native Feature Importance", filename=f"native_importance_{name}")
                info["permutation"] = perm_imp
                info["native"] = native_imp
            except Exception as exc:
                logger.warning("Permutation importance failed for %s: %s", name, exc)
                info["permutation"] = {"error": str(exc)}

        return info

    def _persist_model(self, full_pipeline, result: ModelResult) -> Optional[str]:
        """Save model + metadata to disk."""
        cfg = self.config
        from .persistence.metadata import ModelMetadata
        from .persistence.model_store import ModelStore

        store = ModelStore(model_dir=cfg.persistence.model_dir)
        meta = ModelMetadata(
            model_name=result.model_name,
            task_type=self.report.task_type,
            metrics=result.test_metrics,
            feature_info=self.report.feature_info,
            training_stats=self.report.split,
            config_snapshot=cfg.to_dict(),
            params=result.best_params,
            target=self.report.target,
            feature_names=self._feature_engineer.info_.feature_names if self._feature_engineer else [],
        )
        _, _, model_id = store.save(full_pipeline, meta)
        self.report.artifacts[f"model_{result.model_name}"] = model_id
        logger.info("Persisted model %s → %s", result.model_name, model_id)
        return model_id

    def _track_model(self, tracker, result: ModelResult) -> None:
        """Log model results to MLflow."""
        tracker.log_params({"model": result.model_name, **result.best_params})
        tracker.log_metrics({"cv_score": result.cv_score, **result.test_metrics})
        if result.pipeline is not None:
            tracker.log_model(result.pipeline)
        if self._feature_engineer is not None:
            tracker.log_feature_metadata(self._feature_engineer.info_)

    def _select_best_model(self, scoring: str) -> None:
        """Determine the best model based on CV score or test metrics."""
        if not self.report.model_results:
            return
        # Use test metric if available, else CV score.
        metric_key = self._primary_metric_key(scoring)
        best = None
        best_val = -1e9
        for r in self.report.model_results:
            val = r.test_metrics.get(metric_key, r.cv_score)
            if val > best_val:
                best_val = val
                best = r
        if best is not None:
            self.report.best_model = best.model_name
            self.report.best_score = best_val

    @staticmethod
    def _primary_metric_key(scoring: str) -> str:
        """Map a scoring string to a test-metric key."""
        mapping = {
            "f1": "f1", "f1_macro": "f1", "f1_weighted": "f1",
            "accuracy": "accuracy", "precision": "precision", "recall": "recall",
            "roc_auc": "roc_auc", "average_precision": "pr_auc",
            "neg_root_mean_squared_error": "rmse",
            "neg_mean_squared_error": "rmse",
            "neg_mean_absolute_error": "mae",
            "r2": "r2",
        }
        return mapping.get(scoring, scoring)

    def _write_report(self) -> None:
        """Write the final pipeline report to disk."""
        cfg = self.config
        report_dir = Path(cfg.evaluation.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / "pipeline_report.json"
        save_json(self.report.to_dict(), path)
        self.report.artifacts["pipeline_report"] = str(path)
        logger.info("Pipeline report saved to %s", path)


__all__ = ["MLForgePipeline", "PipelineReport", "ModelResult"]
