"""The orchestrating AutoML pipeline.

Stage-based design: each stage is a function receiving and returning a
PipelineContext, so stages are individually testable and the flow is easy
to extend. Stages:

    load -> detect -> validate -> eda -> clean -> split
         -> preprocess -> compare (tune + train each model)
         -> evaluate (best model on test) -> explain -> persist

Leakage prevention guarantees:
- preprocessor is fitted on the training split only
- SMOTE (if enabled) is applied to the training split only
- ID-like columns and user-listed leakage columns are dropped before splitting
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from automl.core.config import AutoMLConfig
from automl.core.constants import TASK_CLASSIFICATION
from automl.core.exceptions import PipelineError, ValidationError
from automl.core.logging import get_logger
from automl.core.tracking import ExperimentTracker
from automl.core.utils import ensure_dir, set_global_seed
from automl.comparison.comparator import compare_models
from automl.detection.dataset_detector import (FeatureMetadata, detect_dataset)
from automl.eda.eda import generate_eda
from automl.evaluation.evaluator import compute_metrics
from automl.evaluation.plots import generate_evaluation_plots
from automl.explainability.explainer import explain_model
from automl.features.imbalance import apply_smote
from automl.features.preprocessing import build_preprocessor
from automl.features.splits import split_data
from automl.models.registry import get_applicable_models
from automl.persistence.registry import save_model_bundle
from automl.validation.data_validator import validate_dataset

logger = get_logger()


@dataclass
class PipelineContext:
    config: AutoMLConfig
    df: Optional[pd.DataFrame] = None
    metadata: Optional[FeatureMetadata] = None
    validation_report: Optional[dict] = None
    eda_report: Optional[dict] = None
    splits: dict = field(default_factory=dict)
    preprocessor: Any = None
    feature_names: list[str] = field(default_factory=list)
    comparison: dict = field(default_factory=dict)
    test_metrics: dict = field(default_factory=dict)
    explanation: dict = field(default_factory=dict)
    model_path: Optional[str] = None
    tracker: Optional[ExperimentTracker] = None
    started_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------- stages ----

def stage_load(ctx: PipelineContext) -> PipelineContext:
    path = Path(ctx.config.data.path)
    if not path.exists():
        raise PipelineError(f"Dataset not found: {path}")
    ctx.df = pd.read_csv(path)
    logger.info(f"Loaded dataset {path} — {ctx.df.shape[0]} rows x {ctx.df.shape[1]} cols")
    return ctx


def stage_detect(ctx: PipelineContext) -> PipelineContext:
    ctx.metadata = detect_dataset(ctx.df, ctx.config.data.target_column,
                                  ctx.config.data.task)
    logger.info(f"Detected task={ctx.metadata.task}, target='{ctx.metadata.target_column}', "
                f"features: {len(ctx.metadata.numeric_columns)} numeric, "
                f"{len(ctx.metadata.categorical_columns)} categorical, "
                f"{len(ctx.metadata.boolean_columns)} boolean, "
                f"{len(ctx.metadata.datetime_columns)} datetime, "
                f"id-like: {ctx.metadata.id_columns}")
    return ctx


def stage_validate(ctx: PipelineContext) -> PipelineContext:
    report = validate_dataset(ctx.df, ctx.metadata)
    ctx.validation_report = report.to_dict()
    for f in report.findings:
        log = logger.warning if f.severity == "warning" else (
            logger.error if f.severity == "error" else logger.info)
        log(f"[validation:{f.check}] {f.message}")
    if not report.passed:
        raise ValidationError(
            f"Dataset validation failed: {[f.message for f in report.errors]}")
    out = ensure_dir(ctx.config.output.reports_dir)
    (out / "validation_report.json").write_text(json.dumps(ctx.validation_report, indent=2))
    return ctx


def stage_eda(ctx: PipelineContext) -> PipelineContext:
    ctx.eda_report = generate_eda(ctx.df, ctx.metadata,
                                  Path(ctx.config.output.reports_dir) / "eda")
    logger.info(f"EDA artifacts: {len(ctx.eda_report['artifacts'])} files")
    return ctx


def stage_clean(ctx: PipelineContext) -> PipelineContext:
    fe = ctx.config.feature_engineering
    df = ctx.df

    # drop exact duplicate rows (keeps first occurrence)
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        logger.info(f"Dropped {before - len(df)} duplicate rows")

    drop_cols = list(ctx.metadata.id_columns) if fe.drop_id_columns else []

    # target-perfect-correlation leakage columns detected in validation
    if fe.drop_leakage_columns and ctx.validation_report:
        for f in ctx.validation_report["findings"]:
            if f["check"] == "leakage_candidate":
                col = f["message"].split("'")[1]
                drop_cols.append(col)

    # heuristic name-based leakage guard: columns identical to target
    target = ctx.metadata.target_column
    if fe.drop_leakage_columns:
        for col in df.columns:
            if col == target or col in drop_cols:
                continue
            s = df[col]
            if s.dtype == object and s.nunique(dropna=True) <= 10:
                # categorical column that perfectly maps to target classes
                try:
                    mapping_ok = (df.groupby(col)[target].nunique() == 1).all() and \
                                 (df.groupby(target)[col].nunique() == 1).all()
                    if mapping_ok:
                        drop_cols.append(col)
                except Exception:
                    pass

    if drop_cols:
        drop_cols = sorted(set(drop_cols))
        logger.info(f"Dropping ID/leakage columns: {drop_cols}")
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        ctx.metadata.dropped_columns = drop_cols
        for lst in ("numeric_columns", "categorical_columns", "boolean_columns",
                    "datetime_columns", "id_columns"):
            setattr(ctx.metadata, lst,
                    [c for c in getattr(ctx.metadata, lst) if c not in drop_cols])
        ctx.metadata.n_features = len(ctx.metadata.feature_columns)

    ctx.df = df
    return ctx


def stage_split(ctx: PipelineContext) -> PipelineContext:
    d = ctx.config.data
    target = ctx.metadata.target_column
    X = ctx.df.drop(columns=[target])
    y = ctx.df[target]
    ctx.splits = split_data(X, y, ctx.metadata.task, d.test_size, d.val_size,
                            d.stratify, ctx.config.random_seed)
    logger.info(f"Splits — train: {len(ctx.splits['X_train'])}, "
                f"val: {len(ctx.splits['X_val'])}, test: {len(ctx.splits['X_test'])}")
    return ctx


def stage_preprocess(ctx: PipelineContext) -> PipelineContext:
    fe = ctx.config.feature_engineering
    ctx.preprocessor = build_preprocessor(ctx.metadata, fe)
    sp = ctx.splits
    X_train = ctx.preprocessor.fit_transform(sp["X_train"], sp["y_train"])
    ctx.splits["X_train_t"] = np.asarray(X_train, dtype=float)
    ctx.splits["X_val_t"] = np.asarray(ctx.preprocessor.transform(sp["X_val"]), dtype=float)
    ctx.splits["X_test_t"] = np.asarray(ctx.preprocessor.transform(sp["X_test"]), dtype=float)
    ctx.feature_names = [str(n) for n in ctx.preprocessor.get_feature_names_out()]

    # SMOTE on the training split only (never val/test) to prevent leakage
    if (fe.handle_imbalance and fe.imbalance_strategy == "smote"
            and ctx.metadata.task == TASK_CLASSIFICATION):
        X_res, y_res = apply_smote(ctx.splits["X_train_t"], sp["y_train"],
                                   seed=ctx.config.random_seed)
        ctx.splits["X_train_t"], ctx.splits["y_train"] = X_res, y_res
        logger.info(f"SMOTE applied: train size {len(sp['y_train'])} -> {len(y_res)}")

    logger.info(f"Preprocessing done — {len(ctx.feature_names)} transformed features")
    return ctx


def stage_compare(ctx: PipelineContext) -> PipelineContext:
    fe = ctx.config.feature_engineering
    class_weight = (fe.handle_imbalance and fe.imbalance_strategy == "class_weight"
                    and ctx.metadata.task == TASK_CLASSIFICATION)
    ctx.comparison = compare_models(
        ctx.splits["X_train_t"], ctx.splits["y_train"],
        ctx.splits["X_val_t"], ctx.splits["y_val"],
        ctx.metadata.task, ctx.config, class_weight=class_weight,
        reports_dir=ctx.config.output.reports_dir)
    if ctx.comparison["best_model_name"] is None:
        raise PipelineError("All models failed — see logs for details")
    logger.info(f"Best model: {ctx.comparison['best_model_name']} "
                f"({ctx.comparison['primary_metric']} on validation)")
    return ctx


def stage_evaluate(ctx: PipelineContext) -> PipelineContext:
    best_name = ctx.comparison["best_model_name"]
    best = ctx.comparison["fitted_models"][best_name]
    task = ctx.metadata.task
    metrics = compute_metrics(best, ctx.splits["X_test_t"], ctx.splits["y_test"], task,
                              ctx.config.evaluation.metrics or None)
    ctx.test_metrics = {k: v for k, v in metrics.items() if k != "residuals"}
    logger.info(f"Test metrics: "
                f"{ {k: round(v, 4) for k, v in ctx.test_metrics.items() if isinstance(v, float)} }")

    if ctx.config.evaluation.generate_plots:
        arts = generate_evaluation_plots(best, ctx.splits["X_test_t"],
                                         ctx.splits["y_test"], task,
                                         ctx.config.output.reports_dir)
        ctx.test_metrics["plot_artifacts"] = arts

    out = ensure_dir(ctx.config.output.reports_dir)
    (out / "evaluation_report.json").write_text(json.dumps(
        {k: v for k, v in ctx.test_metrics.items() if isinstance(v, (int, float, list))},
        indent=2, default=str))
    return ctx


def stage_explain(ctx: PipelineContext) -> PipelineContext:
    if not ctx.config.explainability.enabled:
        return ctx
    best_name = ctx.comparison["best_model_name"]
    best = ctx.comparison["fitted_models"][best_name]
    wrapper = get_applicable_models(ctx.metadata.task)[best_name]
    ctx.explanation = explain_model(
        best, ctx.splits["X_test_t"], ctx.splits["y_test"], ctx.metadata.task,
        ctx.feature_names, is_tree_based=wrapper.is_tree_based,
        shap_sample_size=ctx.config.explainability.shap_sample_size,
        permutation_repeats=ctx.config.explainability.permutation_repeats,
        seed=ctx.config.random_seed,
        output_dir=Path(ctx.config.output.reports_dir) / "explanations")
    logger.info(f"Explanation artifacts: {len(ctx.explanation['artifacts'])} files")
    return ctx


def stage_persist(ctx: PipelineContext) -> PipelineContext:
    best_name = ctx.comparison["best_model_name"]
    best = ctx.comparison["fitted_models"][best_name]
    stats = {
        "n_train": len(ctx.splits["y_train"]),
        "n_val": len(ctx.splits["y_val"]),
        "n_test": len(ctx.splits["y_test"]),
        "n_features_in": ctx.metadata.n_features,
        "n_features_transformed": len(ctx.feature_names),
        "duration_seconds": round(time.time() - ctx.started_at, 2),
        "best_model_name": best_name,
    }
    path = save_model_bundle(
        model=best, preprocessor=ctx.preprocessor, metadata=ctx.metadata,
        metrics={k: v for k, v in ctx.test_metrics.items() if isinstance(v, (int, float, list))},
        best_params=ctx.comparison["best_params"].get(best_name, {}),
        config_snapshot=ctx.config.model_dump(), training_stats=stats,
        models_dir=ctx.config.output.models_dir, name="best_model")
    ctx.model_path = str(path)
    logger.info(f"Model bundle saved: {path}")
    return ctx


PIPELINE_STAGES = [
    ("load", stage_load),
    ("detect", stage_detect),
    ("validate", stage_validate),
    ("eda", stage_eda),
    ("clean", stage_clean),
    ("split", stage_split),
    ("preprocess", stage_preprocess),
    ("compare", stage_compare),
    ("evaluate", stage_evaluate),
    ("explain", stage_explain),
    ("persist", stage_persist),
]


def run_pipeline(config: AutoMLConfig | str,
                 stages: Optional[list[str]] = None) -> PipelineContext:
    """Run the full (or partial) pipeline. `config` may be an AutoMLConfig
    or a path to a YAML file."""
    if isinstance(config, (str, Path)):
        config = AutoMLConfig.from_yaml(config)
    set_global_seed(config.random_seed)
    ensure_dir(config.output.reports_dir)
    ensure_dir(config.output.models_dir)
    ensure_dir(config.output.logs_dir)

    ctx = PipelineContext(config=config)
    wanted = set(stages) if stages else None

    with ExperimentTracker(config) as tracker:
        ctx.tracker = tracker
        tracker.log_config(config)

        for name, stage in PIPELINE_STAGES:
            if wanted and name not in wanted:
                continue
            logger.info(f"--- Stage: {name} ---")
            ctx = stage(ctx)

            # stream key results into MLflow as they appear
            if tracker.enabled:
                if name == "compare":
                    lb = ctx.comparison["leaderboard"]
                    for row in lb.itertuples():
                        for col in lb.columns:
                            if col.startswith("val_"):
                                v = getattr(row, col, None)
                                if isinstance(v, (int, float)) and v == v:
                                    tracker.log_metrics({v and f"{row.model}.{col}": v})
                    tracker.log_artifact(ctx.comparison["leaderboard_path"])
                    if ctx.comparison.get("leaderboard_plot"):
                        tracker.log_artifact(ctx.comparison["leaderboard_plot"])
                elif name == "evaluate":
                    tracker.log_metrics(
                        {f"test.{k}": v for k, v in ctx.test_metrics.items()
                         if isinstance(v, (int, float))})
                    tracker.log_artifacts(ctx.test_metrics.get("plot_artifacts", []))
                    tracker.log_artifact(Path(config.output.reports_dir) / "evaluation_report.json")
                elif name == "explain" and ctx.explanation:
                    tracker.log_artifacts(ctx.explanation.get("artifacts", []))
                elif name == "persist":
                    best = ctx.comparison["fitted_models"][ctx.comparison["best_model_name"]]
                    tracker.log_model(best)
                    tracker.log_artifact(ctx.model_path)
                elif name == "validate":
                    tracker.log_artifact(Path(config.output.reports_dir) / "validation_report.json")
                elif name == "eda":
                    tracker.log_artifacts(ctx.eda_report.get("artifacts", []))

    logger.info(f"Pipeline finished in {time.time() - ctx.started_at:.1f}s. "
                f"Best model: {ctx.comparison.get('best_model_name')}")
    return ctx
