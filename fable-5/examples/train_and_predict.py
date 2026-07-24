"""Example: programmatic MLForge workflow (train -> load bundle -> predict).

Run from the repository root with the venv active:

    python examples/train_and_predict.py
"""
from __future__ import annotations

import json
from pathlib import Path

from mlforge.core import load_config
from mlforge.pipeline import run_training
from mlforge.registry import load_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # 1. Load and validate the YAML config (Pydantic-typed).
    config = load_config(PROJECT_ROOT / "configs" / "titanic.yaml")

    # 2. Run the full training pipeline (same as `mlforge train`).
    summary = run_training(config, project_root=str(PROJECT_ROOT))
    print("Best model:", summary["best_model"])
    print("Test metrics:", json.dumps(summary["test_metrics"], indent=2))

    # 3. Reload the persisted bundle and predict on new records.
    bundle = load_bundle(
        PROJECT_ROOT / "models" / config.experiment_name, run_id="latest"
    )
    with open(PROJECT_ROOT / "examples" / "titanic_samples.json") as f:
        records = json.load(f)
    preds = bundle.pipeline.predict(__import__("pandas").DataFrame(records))
    print("Predictions for sample passengers:", preds.tolist())


if __name__ == "__main__":
    main()
