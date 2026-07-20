"""AutoML command-line interface.

Commands: train, evaluate, predict, compare, explain, benchmark, serve,
clean, validate.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import click
import pandas as pd

from automl.core.config import AutoMLConfig
from automl.core.logging import get_logger

logger = get_logger()


@click.group()
@click.version_option(package_name="automl-framework")
def app() -> None:
    """AutoML — production-ready ML automation for tabular data."""


@app.command()
@click.option("--config", required=True, type=click.Path(exists=True),
              help="Path to YAML config")
def train(config: str) -> None:
    """Run the full training pipeline."""
    from automl.core.pipeline import run_pipeline
    ctx = run_pipeline(config)
    click.echo(f"\nBest model : {ctx.comparison['best_model_name']}")
    click.echo(f"Test metrics: "
               f"{json.dumps({k: round(v, 4) for k, v in ctx.test_metrics.items() if isinstance(v, float)})}")
    click.echo(f"Saved to   : {ctx.model_path}")


@app.command()
@click.option("--config", required=True, type=click.Path(exists=True))
def validate(config: str) -> None:
    """Run data loading, detection and validation only (no training)."""
    from automl.core.pipeline import run_pipeline
    ctx = run_pipeline(config, stages=["load", "detect", "validate"])
    click.echo(json.dumps(ctx.validation_report, indent=2))


@app.command()
@click.option("--config", required=True, type=click.Path(exists=True))
def compare(config: str) -> None:
    """Train/tune all configured models and print the leaderboard."""
    from automl.core.pipeline import run_pipeline
    ctx = run_pipeline(config, stages=["load", "detect", "validate", "clean",
                                       "split", "preprocess", "compare"])
    click.echo(ctx.comparison["leaderboard"].to_string(index=False))
    click.echo(f"\nLeaderboard saved: {ctx.comparison['leaderboard_path']}")


@app.command()
@click.option("--model", "model_path", required=True, type=click.Path(exists=True),
              help="Path to a saved model bundle (.joblib)")
@click.option("--data", required=True, type=click.Path(exists=True),
              help="CSV with raw features + target column")
def evaluate(model_path: str, data: str) -> None:
    """Evaluate a saved model bundle on new labelled data."""
    from automl.evaluation.evaluator import compute_metrics
    from automl.evaluation.plots import generate_evaluation_plots
    from automl.inference.predictor import Predictor

    predictor = Predictor.load(model_path)
    df = pd.read_csv(data)
    target = predictor.metadata.target_column
    if target not in df.columns:
        raise click.ClickException(f"Target column '{target}' not found in {data}")
    y = df[target]
    X = df.drop(columns=[target])
    X_t = predictor.preprocessor.transform(predictor._validate_and_prepare(X))
    metrics = compute_metrics(predictor.model, X_t, y, predictor.task)
    click.echo(json.dumps({k: v for k, v in metrics.items()
                           if isinstance(v, (int, float, list))}, indent=2))
    arts = generate_evaluation_plots(predictor.model, X_t, y, predictor.task,
                                     "reports", prefix="cli_eval")
    click.echo(f"Plots: {arts}")


@app.command()
@click.option("--model", "model_path", required=True, type=click.Path(exists=True))
@click.option("--input", "input_path", required=True, type=click.Path(exists=True),
              help="CSV of raw feature rows")
@click.option("--output", "output_path", default="predictions.csv",
              help="Where to write predictions CSV")
def predict(model_path: str, input_path: str, output_path: str) -> None:
    """Generate predictions for a CSV of raw rows."""
    from automl.inference.predictor import Predictor
    predictor = Predictor.load(model_path)
    df = pd.read_csv(input_path)
    result = predictor.predict_frame(df)
    out = pd.concat([df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
    out.to_csv(output_path, index=False)
    click.echo(f"Wrote {len(out)} predictions to {output_path}")


@app.command()
@click.option("--model", "model_path", required=True, type=click.Path(exists=True))
@click.option("--data", required=True, type=click.Path(exists=True),
              help="CSV with raw features + target column")
def explain(model_path: str, data: str) -> None:
    """Generate SHAP / permutation explanations for a saved model."""
    from automl.explainability.explainer import explain_model
    from automl.inference.predictor import Predictor
    from automl.models.registry import get_applicable_models

    predictor = Predictor.load(model_path)
    df = pd.read_csv(data)
    target = predictor.metadata.target_column
    y = df[target]
    X = df.drop(columns=[target])
    X_t = predictor.preprocessor.transform(predictor._validate_and_prepare(X))
    feat_names = [str(n) for n in predictor.preprocessor.get_feature_names_out()]
    cls_name = type(predictor.model).__name__
    is_tree = any(tok in cls_name for tok in
                  ("LGBM", "XGB", "CatBoost", "Forest", "Boosting", "ExtraTrees"))
    res = explain_model(predictor.model, X_t, y, predictor.task, feat_names,
                        is_tree_based=is_tree,
                        output_dir="reports/explanations")
    click.echo(f"Explanation artifacts: {res['artifacts']}")


@app.command()
@click.option("--config", required=True, type=click.Path(exists=True))
@click.option("--seeds", default=2, help="Number of seeds to average over")
def benchmark(config: str, seeds: int) -> None:
    """Run the pipeline across multiple seeds and report metric stability."""
    from automl.core.pipeline import run_pipeline
    base = AutoMLConfig.from_yaml(config)
    rows = []
    for i in range(seeds):
        cfg = base.model_copy(deep=True)
        cfg.random_seed = base.random_seed + i
        cfg.tracking.experiment_name = f"{base.tracking.experiment_name}_bench"
        ctx = run_pipeline(cfg)
        row = {"seed": cfg.random_seed, "best_model": ctx.comparison["best_model_name"]}
        row.update({k: v for k, v in ctx.test_metrics.items() if isinstance(v, float)})
        rows.append(row)
    df = pd.DataFrame(rows)
    click.echo(df.to_string(index=False))
    num = df.select_dtypes("number").drop(columns=["seed"])
    click.echo(f"\nMean:\n{num.mean().round(4).to_string()}")
    click.echo(f"\nStd:\n{num.std().round(4).to_string()}")
    out = Path("reports/benchmark.csv")
    df.to_csv(out, index=False)
    click.echo(f"Saved: {out}")


@app.command()
@click.option("--model", "model_path", default="models/best_model.joblib",
              type=click.Path(exists=True))
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000)
def serve(model_path: str, host: str, port: int) -> None:
    """Launch the FastAPI inference server."""
    import os
    os.environ["AUTOML_MODEL_PATH"] = model_path
    import uvicorn
    uvicorn.run("automl.api.server:create_app", factory=True,
                host=host, port=port)


@app.command()
@click.option("--yes", is_flag=True, help="Skip confirmation")
def clean(yes: bool) -> None:
    """Remove generated artifacts (logs, reports, experiments, models)."""
    targets = ["reports", "logs", "experiments", "models", "mlruns"]
    existing = [t for t in targets if Path(t).exists()]
    if not existing:
        click.echo("Nothing to clean.")
        return
    if not yes:
        click.confirm(f"Delete {existing}?", abort=True)
    for t in existing:
        shutil.rmtree(t)
        click.echo(f"Removed {t}/")


if __name__ == "__main__":
    app()
