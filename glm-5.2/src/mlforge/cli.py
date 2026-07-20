"""Click-based CLI for mlforge.

Commands:
    train       Run the full ML pipeline on a dataset.
    evaluate    Evaluate a saved model on a dataset.
    predict     Make predictions with a saved model.
    compare     Compare saved models.
    explain     Generate SHAP + importance explanations for a saved model.
    benchmark   Benchmark multiple models on a dataset.
    serve       Start the FastAPI inference server.
    clean       Remove generated artifacts (reports, models, mlruns).
    validate    Validate a dataset without training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click

from .config import load_config
from .utils import get_logger, setup_logging

logger = get_logger("cli")


def _load_config(ctx: click.Context, param, value):
    """Callback to load a YAML config file into ctx.obj."""
    if value is None:
        return None
    cfg = load_config(value)
    if ctx.obj is None:
        ctx.obj = {}
    ctx.obj["config"] = cfg
    ctx.obj["config_path"] = value
    return cfg


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version="0.1.0", prog_name="mlforge")
@click.pass_context
def cli(ctx: click.Context):
    """mlforge — Production-ready ML automation framework."""
    ctx.ensure_object(dict)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="Path to YAML config file.")
@click.option("--data", "-d", type=click.Path(exists=True), default=None, help="Override dataset path.")
@click.option("--models", "-m", type=str, default=None, help="Comma-separated model names to override config.")
@click.option("--trials", "-n", type=int, default=None, help="Override HPO n_trials.")
@click.option("--no-tune", is_flag=True, default=False, help="Disable HPO tuning.")
@click.option("--no-explain", is_flag=True, default=False, help="Disable explainability.")
@click.option("--no-track", is_flag=True, default=False, help="Disable MLflow tracking.")
@click.pass_context
def train(ctx, config, data, models, trials, no_tune, no_explain, no_track):
    """Run the full ML pipeline on a dataset."""
    from .pipeline import MLForgePipeline

    cfg = load_config(config)
    if data:
        cfg.data.path = data
    if models:
        cfg.models.models = [m.strip() for m in models.split(",")]
    if trials is not None:
        cfg.tuning.n_trials = trials
    if no_tune:
        cfg.tuning.enabled = False
        cfg.pipeline.tune = False
    if no_explain:
        cfg.explainability.enabled = False
        cfg.pipeline.explain = False
    if no_track:
        cfg.tracking.enabled = False
        cfg.pipeline.track = False

    setup_logging(level=cfg.log_level, log_file=cfg.log_file)
    click.echo(f"Training with config: {config}")
    click.echo(f"  Dataset: {cfg.data.path}")
    click.echo(f"  Models: {cfg.models.models}")
    click.echo(f"  Task: {cfg.data.task}")
    click.echo(f"  HPO trials: {cfg.tuning.n_trials}")

    pipe = MLForgePipeline(cfg)
    report = pipe.run()

    click.echo("")
    click.echo("=" * 50)
    click.echo("Training complete!")
    click.echo(f"  Task: {report.task_type}")
    click.echo(f"  Best model: {report.best_model} (score={report.best_score:.4f})")
    click.echo(f"  Elapsed: {report.elapsed_seconds:.1f}s")
    click.echo(f"  Report: {report.artifacts.get('pipeline_report', 'N/A')}")
    for r in report.model_results:
        click.echo(f"  {r.model_name}: cv={r.cv_score:.4f}, test={r.test_metrics}, id={r.model_id}")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--model-id", "-m", required=True, help="Saved model ID to evaluate.")
@click.option("--data", "-d", required=True, type=click.Path(exists=True), help="Dataset to evaluate on.")
@click.option("--target", "-t", type=str, default=None, help="Target column name.")
@click.option("--report-dir", "-r", type=click.Path(), default="reports/eval_cli", help="Directory for evaluation reports.")
@click.option("--model-dir", default=None, help="Model directory (overrides config).")
@click.pass_context
def evaluate(ctx, model_id, data, target, report_dir, model_dir):
    """Evaluate a saved model on a dataset."""
    from .config import MLForgeConfig
    from .persistence.model_store import ModelStore
    from .data.loader import load_data
    from .data.detector import ColumnDetector, TaskDetector
    from .features.engine import FeatureEngineer
    from .evaluation.classifier_eval import ClassifierEvaluator
    from .evaluation.regressor_eval import RegressorEvaluator

    cfg = MLForgeConfig()
    store = ModelStore(model_dir=model_dir or cfg.persistence.model_dir)
    pipeline, metadata = store.load(model_id)
    task = metadata.task_type

    df = load_data(data, target=target or metadata.target)
    if target is None:
        target = metadata.target or df.columns[-1]
    X = df.drop(columns=[target])
    y = df[target]

    # The pipeline includes preprocessing + model, so we can predict directly.
    y_pred = pipeline.predict(X)
    y_proba = None
    try:
        y_proba = pipeline.predict_proba(X)
    except Exception:
        pass

    if task == "classification":
        evaluator = ClassifierEvaluator(report_dir=report_dir, plots=True)
        avg = "binary" if y.nunique() <= 2 else "macro"
        report = evaluator.evaluate(pipeline, X, y, model_name=model_id, average=avg)
    else:
        evaluator = RegressorEvaluator(report_dir=report_dir, plots=True)
        report = evaluator.evaluate(pipeline, X, y, model_name=model_id)

    click.echo(f"Evaluation of {model_id}:")
    click.echo(f"  Task: {task}")
    click.echo(f"  Metrics: {report.metrics}")
    click.echo(f"  Plots: {list(report.plots.keys())}")


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--model-id", "-m", required=True, help="Saved model ID.")
@click.option("--data", "-d", required=True, type=click.Path(exists=True), help="Input data (CSV/parquet/json).")
@click.option("--output", "-o", type=click.Path(), default=None, help="Output file for predictions (JSON).")
@click.option("--model-dir", default=None, help="Model directory (overrides config).")
@click.pass_context
def predict(ctx, model_id, data, output, model_dir):
    """Make predictions with a saved model."""
    from .config import MLForgeConfig
    from .persistence.model_store import ModelStore
    from .data.loader import load_data

    cfg = MLForgeConfig()
    store = ModelStore(model_dir=model_dir or cfg.persistence.model_dir)
    pipeline, metadata = store.load(model_id)

    df = load_data(data)
    # Drop target if present.
    if metadata.target and metadata.target in df.columns:
        df = df.drop(columns=[metadata.target])

    preds = pipeline.predict(df)
    result = {"model_id": model_id, "predictions": preds.tolist()}

    try:
        proba = pipeline.predict_proba(df)
        result["probabilities"] = proba.tolist()
    except Exception:
        pass

    if output:
        with open(output, "w") as f:
            json.dump(result, f, indent=2)
        click.echo(f"Predictions saved to {output}")
    else:
        click.echo(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--model-dir", "-m", type=click.Path(), default="models", help="Model directory.")
@click.option("--output", "-o", type=click.Path(), default=None, help="Output comparison file (JSON).")
@click.pass_context
def compare(ctx, model_dir, output):
    """Compare all saved models."""
    from .persistence.model_store import ModelStore

    store = ModelStore(model_dir=model_dir)
    models = store.list_models()
    if not models:
        click.echo("No saved models found.")
        return

    click.echo(f"Found {len(models)} saved models:")
    click.echo("-" * 80)
    for m in models:
        click.echo(f"  ID: {m['model_id']}")
        click.echo(f"    Name: {m['model_name']}, Task: {m['task_type']}")
        click.echo(f"    Metrics: {m['metrics']}")
        click.echo(f"    Timestamp: {m['timestamp']}")
        click.echo("")

    if output:
        with open(output, "w") as f:
            json.dump(models, f, indent=2)
        click.echo(f"Comparison saved to {output}")


# ---------------------------------------------------------------------------
# explain
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--model-id", "-m", required=True, help="Saved model ID.")
@click.option("--data", "-d", required=True, type=click.Path(exists=True), help="Dataset for explanation.")
@click.option("--report-dir", "-r", type=click.Path(), default="reports/explain_cli", help="Output directory.")
@click.option("--model-dir", default=None, help="Model directory (overrides config).")
@click.pass_context
def explain(ctx, model_id, data, report_dir, model_dir):
    """Generate SHAP + permutation importance for a saved model."""
    from .config import MLForgeConfig
    from .persistence.model_store import ModelStore
    from .data.loader import load_data
    from .explainability.shap_explainer import SHAPExplainer
    from .explainability.importance import FeatureImportance

    cfg = MLForgeConfig()
    store = ModelStore(model_dir=model_dir or cfg.persistence.model_dir)
    pipeline, metadata = store.load(model_id)

    df = load_data(data, target=metadata.target)
    target = metadata.target or df.columns[-1]
    X = df.drop(columns=[target])
    y = df[target]

    # Transform through preprocessing part of pipeline.
    X_transformed = X
    if "preprocess" in pipeline.named_steps:
        X_transformed = pipeline.named_steps["preprocess"].transform(X)
    model = pipeline.named_steps["model"]

    feature_names = metadata.feature_names or None

    shap_explainer = SHAPExplainer(report_dir=report_dir)
    shap_result = shap_explainer.explain(model, X_transformed, feature_names=feature_names, model_name=model_id)

    fi = FeatureImportance(report_dir=report_dir)
    perm = fi.permutation_importance(model, X_transformed, y, feature_names=feature_names)
    native = fi.native_importance(model, feature_names=feature_names)

    click.echo(f"Explanation for {model_id}:")
    click.echo(f"  SHAP explainer: {shap_result.get('explainer_type')}")
    click.echo(f"  SHAP plots: {list(shap_result.get('plots', {}).keys())}")
    click.echo(f"  Permutation importance: {perm}")
    click.echo(f"  Native importance: {native}")


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="Path to YAML config file.")
@click.option("--data", "-d", type=click.Path(exists=True), default=None, help="Override dataset path.")
@click.option("--models", "-m", type=str, default=None, help="Comma-separated model names.")
@click.option("--trials", "-n", type=int, default=3, help="HPO trials per model.")
@click.pass_context
def benchmark(ctx, config, data, models, trials):
    """Benchmark multiple models on a dataset (quick comparison)."""
    from .pipeline import MLForgePipeline

    cfg = load_config(config)
    if data:
        cfg.data.path = data
    if models:
        cfg.models.models = [m.strip() for m in models.split(",")]
    cfg.tuning.n_trials = trials
    cfg.pipeline.explain = False
    cfg.explainability.enabled = False

    click.echo(f"Benchmarking {cfg.models.models} with {trials} trials each...")
    pipe = MLForgePipeline(cfg)
    report = pipe.run()

    click.echo("")
    click.echo("Benchmark Results:")
    click.echo("-" * 60)
    for r in report.model_results:
        click.echo(f"  {r.model_name}: cv={r.cv_score:.4f}, test={r.test_metrics}")
    click.echo(f"  Best: {report.best_model} ({report.best_score:.4f})")


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--host", "-h", default="0.0.0.0", help="Host to bind.")
@click.option("--port", "-p", default=8000, type=int, help="Port to bind.")
@click.option("--model-id", "-m", default=None, help="Model ID to serve (latest if not specified).")
@click.option("--model-dir", "-d", default="models", help="Model directory.")
@click.pass_context
def serve(ctx, host, port, model_id, model_dir):
    """Start the FastAPI inference server."""
    import os

    if model_id:
        os.environ["MLFORGE_MODEL_ID"] = model_id
    os.environ["MLFORGE_MODEL_DIR"] = model_dir

    click.echo(f"Starting mlforge server on {host}:{port}...")
    click.echo(f"  Model ID: {model_id or '(latest)'}")
    click.echo(f"  Model dir: {model_dir}")

    import uvicorn

    uvicorn.run("mlforge.serving.app:app", host=host, port=port, log_level="info")


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--reports", is_flag=True, help="Remove reports directory.")
@click.option("--models", is_flag=True, help="Remove models directory.")
@click.option("--mlruns", is_flag=True, help="Remove mlruns directory.")
@click.option("--all", "clean_all", is_flag=True, help="Remove all generated artifacts.")
@click.pass_context
def clean(ctx, reports, models, mlruns, clean_all):
    """Remove generated artifacts (reports, models, mlruns)."""
    import shutil

    targets = []
    if reports or clean_all:
        targets.append("reports")
    if models or clean_all:
        targets.append("models")
    if mlruns or clean_all:
        targets.append("mlruns")

    if not targets:
        click.echo("Nothing to clean. Specify --reports, --models, --mlruns, or --all.")
        return

    for target in targets:
        path = Path(target)
        if path.exists():
            shutil.rmtree(path)
            click.echo(f"Removed {target}/")
        else:
            click.echo(f"{target}/ does not exist.")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True), help="Path to YAML config file.")
@click.option("--data", "-d", type=click.Path(exists=True), default=None, help="Override dataset path.")
@click.pass_context
def validate(ctx, config, data):
    """Validate a dataset without training."""
    from .data.loader import load_data
    from .data.detector import ColumnDetector, TaskDetector
    from .data.validator import DataValidator

    cfg = load_config(config)
    if data:
        cfg.data.path = data

    df = load_data(cfg.data.path, target=cfg.data.target)
    target = cfg.data.target or df.columns[-1]

    detector = ColumnDetector()
    detection = detector.detect(df, target=target)

    task = cfg.data.task
    if task == "auto":
        task = TaskDetector().detect(df, target)

    validator = DataValidator(
        max_missing_ratio=cfg.data.max_missing_ratio,
        min_unique_ratio=cfg.data.min_unique_ratio,
    )
    report = validator.validate(df, detection=detection, target=target)

    click.echo(f"Dataset: {cfg.data.path}")
    click.echo(f"  Shape: {df.shape}")
    click.echo(f"  Target: {target}")
    click.echo(f"  Task: {task}")
    click.echo(f"  Numerical: {detection.numerical}")
    click.echo(f"  Categorical: {detection.categorical}")
    click.echo(f"  Boolean: {detection.boolean}")
    click.echo(f"  Datetime: {detection.datetime}")
    click.echo("")
    click.echo(report.summary())


def main():
    """Entry point for the mlforge CLI."""
    cli(obj={})


if __name__ == "__main__":
    main()
