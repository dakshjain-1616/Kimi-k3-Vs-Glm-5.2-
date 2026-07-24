"""High-level pipeline orchestrator used by the CLI and benchmark command.

``run_training(config)`` performs the full workflow:
load -> validate -> profile -> EDA -> train (HPO+CV) -> evaluate -> explain
-> MLflow tracking -> persistence bundle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlforge.core.config import MLForgeConfig
from mlforge.core.logging import get_logger
from mlforge.data import DatasetProfiler, load_dataset
from mlforge.data.validator import DataValidator
from mlforge.evaluation import Evaluator
from mlforge.explain import Explainer
from mlforge.registry import save_bundle
from mlforge.tracking import MLflowTracker
from mlforge.training import Trainer

logger = get_logger("pipeline")


def run_training(
    config: MLForgeConfig,
    project_root: str | Path = ".",
    run_eda: bool = False,
    run_explain: bool = True,
) -> dict[str, Any]:
    """Execute the full training pipeline. Returns a summary dict."""
    root = Path(project_root)
    exp = config.experiment_name
    reports_dir = root / config.output.reports_dir / exp

    # 1. Load + validate + profile
    df = load_dataset(
        config.dataset.source,
        cache_dir=root / "datasets",
        datetime_columns=config.dataset.datetime_columns,
        drop_columns=config.dataset.drop_columns,
    )
    validation = DataValidator().validate(df, target=config.dataset.target).to_dict()
    if not validation["is_valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")
    profile = DatasetProfiler(config.features.max_onehot_cardinality).profile(
        df, target=config.dataset.target, task_type=config.dataset.task_type
    )

    if run_eda:
        from mlforge.data.eda import generate_eda_report

        generate_eda_report(df, profile, reports_dir / "eda")

    # 2. Train (HPO + CV + leaderboard + best refit)
    trainer = Trainer(config, profile)
    result = trainer.train(df)

    # 3. Evaluate on held-out test set
    eval_dir = reports_dir / "evaluation"
    evaluator = Evaluator(profile.task_type, eval_dir)
    metrics = evaluator.evaluate(result.best_pipeline, result.X_test, result.y_test)

    # 4. Explain
    explain_dir = reports_dir / "explainability"
    if run_explain:
        try:
            explainer = Explainer(profile.task_type, explain_dir, seed=config.seed)
            explainer.explain(
                result.best_pipeline,
                result.X_test,
                result.y_test,
                model_name=result.best_model_key,
            )
        except Exception as exc:  # never fail a run because of explainability
            logger.error("Explainability failed: %s", exc)

    # 5. Persist bundle
    feature_metadata = {
        "input_columns": list(result.X_train.columns),
        "transformed_feature_names": result.feature_names,
        "task_type": profile.task_type,
        "target": profile.target,
        "profile": profile.to_dict(),
        "validation": validation,
    }
    stats = dict(result.training_stats)
    stats["best_model"] = result.best_model_key
    stats["best_params"] = result.best_params

    # 6. MLflow tracking (wraps bundle save so run_id can name the bundle)
    tracker = MLflowTracker(config, project_root=root)
    with tracker:
        tracker.log_config()
        tracker.set_tags({"best_model": result.best_model_key, "task_type": profile.task_type})
        tracker.log_leaderboard(result.leaderboard, result.scoring)
        tracker.log_params(result.best_params)
        tracker.log_metrics(metrics, prefix="test")
        tracker.log_model(result.best_pipeline)
        bundle_dir = save_bundle(
            result.best_pipeline,
            config,
            metrics,
            feature_metadata,
            stats,
            leaderboard=result.leaderboard,
            run_id=tracker.run_id,
            project_root=root,
        )
        tracker.log_artifact_dir(eval_dir, artifact_path="evaluation")
        if run_explain and explain_dir.exists():
            tracker.log_artifact_dir(explain_dir, artifact_path="explainability")

    summary = {
        "experiment": exp,
        "task_type": profile.task_type,
        "best_model": result.best_model_key,
        "scoring": result.scoring,
        "leaderboard": result.leaderboard.to_dict(orient="records"),
        "test_metrics": {k: v for k, v in metrics.items() if not isinstance(v, list)},
        "bundle_dir": str(bundle_dir),
        "mlflow_run_id": tracker.run_id,
        "reports_dir": str(reports_dir),
    }
    (reports_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "Run complete: best=%s test_metrics=%s bundle=%s",
        result.best_model_key,
        summary["test_metrics"],
        bundle_dir,
    )
    return summary
