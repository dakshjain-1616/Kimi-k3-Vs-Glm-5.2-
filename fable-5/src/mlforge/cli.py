"""MLForge CLI (Typer).

Commands: train, evaluate, predict, compare, explain, benchmark, serve,
clean, validate — all driven by YAML configs, zero code changes needed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer

from mlforge.core.logging import get_logger, setup_logging

app = typer.Typer(
    name="mlforge",
    help="MLForge — production-ready ML automation framework for tabular data.",
    no_args_is_help=True,
    add_completion=False,
)
logger = get_logger("cli")

ConfigOpt = typer.Option(..., "--config", "-c", help="Path to a YAML experiment config.")


def _load(config_path: str):
    from mlforge.core.config import load_config

    setup_logging()
    return load_config(config_path)


def _resolve_bundle(config_path: Optional[str], bundle: Optional[str]):
    """Resolve a model bundle from an explicit path or the config's latest run."""
    from mlforge.registry import latest_bundle_path, load_bundle

    if bundle:
        return load_bundle(bundle)
    if not config_path:
        raise typer.BadParameter("Provide --config or --bundle to locate a model.")
    cfg = _load(config_path)
    path = latest_bundle_path(cfg.experiment_name, cfg.output.models_dir)
    return load_bundle(path)


# ---------------------------------------------------------------------------
@app.command()
def train(
    config: str = ConfigOpt,
    eda: bool = typer.Option(True, help="Generate an EDA report before training."),
    explain: bool = typer.Option(True, help="Generate explainability reports after training."),
):
    """Run the full pipeline: load → validate → profile → HPO → evaluate → persist."""
    from mlforge.pipeline import run_training

    cfg = _load(config)
    summary = run_training(cfg, run_eda=eda, run_explain=explain)
    typer.echo("\n=== Leaderboard ===")
    for row in summary["leaderboard"]:
        typer.echo(f"  {row}")
    typer.echo(f"\nBest model : {summary['best_model']}")
    typer.echo(f"Test metrics: {json.dumps(summary['test_metrics'])}")
    typer.echo(f"Bundle     : {summary['bundle_dir']}")
    typer.echo(f"MLflow run : {summary['mlflow_run_id']}")


# ---------------------------------------------------------------------------
@app.command()
def evaluate(
    config: str = ConfigOpt,
    bundle: Optional[str] = typer.Option(None, help="Bundle dir (default: latest for config)."),
):
    """Re-evaluate the saved best model on a fresh test split."""
    from mlforge.data import DatasetProfiler, load_dataset
    from mlforge.evaluation import Evaluator
    from mlforge.training import Trainer

    cfg = _load(config)
    mdl = _resolve_bundle(config, bundle)
    df = load_dataset(cfg.dataset.source, datetime_columns=cfg.dataset.datetime_columns,
                      drop_columns=cfg.dataset.drop_columns)
    profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
        df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
    )
    _, _, X_test, _, _, y_test = Trainer(cfg, profile).split(df)
    out = Path(cfg.output.reports_dir) / cfg.experiment_name / "evaluation"
    metrics = Evaluator(profile.task_type, out).evaluate(mdl.pipeline, X_test, y_test)
    typer.echo(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, list)},
                          indent=2))


# ---------------------------------------------------------------------------
@app.command()
def predict(
    input: str = typer.Option(..., "--input", "-i", help="CSV or JSON file with input rows."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Where to write predictions CSV."),
    config: Optional[str] = typer.Option(None, "--config", "-c"),
    bundle: Optional[str] = typer.Option(None, help="Bundle dir (default: latest for config)."),
    proba: bool = typer.Option(False, help="Also output class probabilities."),
):
    """Score new data with a saved model bundle."""
    import pandas as pd

    setup_logging()
    mdl = _resolve_bundle(config, bundle)
    path = Path(input)
    if path.suffix.lower() == ".json":
        records = json.loads(path.read_text())
        df = pd.DataFrame(records if isinstance(records, list) else [records])
    else:
        df = pd.read_csv(path)

    preds = mdl.predict(df)
    result = df.copy()
    result["prediction"] = preds
    if proba and mdl.task_type == "classification":
        probs = mdl.predict_proba(df)
        for i in range(probs.shape[1]):
            result[f"proba_{i}"] = probs[:, i]

    if output:
        result.to_csv(output, index=False)
        typer.echo(f"Wrote {len(result)} predictions to {output}")
    else:
        typer.echo(result.to_string(index=False))


# ---------------------------------------------------------------------------
@app.command()
def compare(
    config: str = ConfigOpt,
    bundle: Optional[str] = typer.Option(None, help="Bundle dir (default: latest for config)."),
):
    """Show the model-comparison leaderboard from the latest run."""
    mdl = _resolve_bundle(config, bundle)
    rows = mdl.training_stats.get("leaderboard", [])
    if not rows:
        typer.echo("No leaderboard found in bundle.")
        raise typer.Exit(1)
    import pandas as pd

    typer.echo(pd.DataFrame(rows).to_string(index=False))
    typer.echo(f"\nBest model: {mdl.training_stats.get('best_model')}")


# ---------------------------------------------------------------------------
@app.command()
def explain(
    config: str = ConfigOpt,
    bundle: Optional[str] = typer.Option(None, help="Bundle dir (default: latest for config)."),
    samples: int = typer.Option(200, help="Max rows used for SHAP."),
):
    """(Re)generate SHAP + feature/permutation importance reports."""
    from mlforge.data import DatasetProfiler, load_dataset
    from mlforge.explain import Explainer
    from mlforge.training import Trainer

    cfg = _load(config)
    mdl = _resolve_bundle(config, bundle)
    df = load_dataset(cfg.dataset.source, datetime_columns=cfg.dataset.datetime_columns,
                      drop_columns=cfg.dataset.drop_columns)
    profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
        df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
    )
    _, _, X_test, _, _, y_test = Trainer(cfg, profile).split(df)
    out = Path(cfg.output.reports_dir) / cfg.experiment_name / "explainability"
    explainer = Explainer(profile.task_type, out, max_shap_samples=samples, seed=cfg.seed)
    res = explainer.explain(mdl.pipeline, X_test, y_test,
                            model_name=mdl.training_stats.get("best_model", "model"))
    typer.echo(f"Explainability reports written to {out}")
    if "shap" in res:
        typer.echo("Top SHAP features: "
                   + json.dumps(dict(list(res["shap"]["top_features"].items())[:5])))


# ---------------------------------------------------------------------------
@app.command()
def benchmark(
    configs: list[str] = typer.Option(
        ["configs/titanic.yaml", "configs/california_housing.yaml"],
        "--config", "-c", help="Configs to run (repeatable)."),
    trials: Optional[int] = typer.Option(None, help="Override HPO trials for a quicker run."),
):
    """Run several experiment configs back-to-back and print a summary table."""
    from mlforge.pipeline import run_training

    setup_logging()
    from mlforge.core.config import load_config

    rows = []
    for cpath in configs:
        cfg = load_config(cpath)
        if trials:
            cfg.hpo.n_trials = trials
        typer.echo(f"\n=== Benchmark: {cfg.experiment_name} ===")
        summary = run_training(cfg, run_eda=False, run_explain=False)
        rows.append({
            "experiment": summary["experiment"],
            "task": summary["task_type"],
            "best_model": summary["best_model"],
            **summary["test_metrics"],
        })
    import pandas as pd

    typer.echo("\n=== Benchmark Summary ===")
    typer.echo(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------------------
@app.command()
def serve(
    config: Optional[str] = typer.Option(None, "--config", "-c"),
    bundle: Optional[str] = typer.Option(None, help="Bundle dir (default: latest for config)."),
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
):
    """Start the FastAPI inference server for a saved model bundle."""
    import os

    import uvicorn

    setup_logging()
    if bundle:
        os.environ["MLFORGE_BUNDLE"] = str(Path(bundle).resolve())
    elif config:
        from mlforge.registry import latest_bundle_path

        cfg = _load(config)
        os.environ["MLFORGE_BUNDLE"] = str(
            latest_bundle_path(cfg.experiment_name, cfg.output.models_dir).resolve()
        )
    typer.echo(f"Serving bundle {os.environ.get('MLFORGE_BUNDLE', '<env MLFORGE_BUNDLE>')}")
    uvicorn.run("mlforge.serving.app:app", host=host, port=port, log_level="info")


# ---------------------------------------------------------------------------
@app.command()
def clean(
    config: Optional[str] = typer.Option(None, "--config", "-c",
                                         help="Only clean this experiment's artifacts."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    mlruns: bool = typer.Option(False, help="Also remove MLflow tracking data."),
):
    """Remove generated artifacts (reports, model bundles, optionally mlruns)."""
    setup_logging()
    targets: list[Path] = []
    if config:
        cfg = _load(config)
        targets.append(Path(cfg.output.reports_dir) / cfg.experiment_name)
        targets.append(Path(cfg.output.models_dir) / cfg.experiment_name)
        if mlruns:
            targets.append(Path(cfg.tracking.tracking_uri))
    else:
        targets.extend([Path("reports"), Path("models")])
        if mlruns:
            targets.append(Path("experiments/mlruns"))

    existing = [t for t in targets if t.exists()]
    if not existing:
        typer.echo("Nothing to clean.")
        return
    typer.echo("Will remove:")
    for t in existing:
        typer.echo(f"  {t}")
    if not yes and not typer.confirm("Proceed?"):
        raise typer.Abort()
    for t in existing:
        shutil.rmtree(t)
        typer.echo(f"Removed {t}")


# ---------------------------------------------------------------------------
@app.command()
def validate(config: str = ConfigOpt):
    """Validate a config file and its dataset (schema, target, missing values)."""
    from mlforge.data import DatasetProfiler, DataValidator, load_dataset

    cfg = _load(config)
    typer.echo(f"Config OK: experiment='{cfg.experiment_name}' seed={cfg.seed}")

    df = load_dataset(cfg.dataset.source, datetime_columns=cfg.dataset.datetime_columns,
                      drop_columns=cfg.dataset.drop_columns)
    report = DataValidator().validate(df, target=cfg.dataset.target)
    profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
        df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
    )
    typer.echo(json.dumps(report.to_dict(), indent=2))
    typer.echo(f"Task type: {profile.task_type} | features: {profile.n_features} "
               f"(num={len(profile.numeric_columns)} cat={len(profile.categorical_columns)} "
               f"bool={len(profile.boolean_columns)} dt={len(profile.datetime_columns)})")
    if not report.is_valid:
        typer.echo("VALIDATION FAILED", err=True)
        raise typer.Exit(1)
    typer.echo("Dataset validation PASSED")


if __name__ == "__main__":
    app()
