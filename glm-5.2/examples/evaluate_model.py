"""Example: Evaluate a saved model on a dataset.

Usage:
    python examples/evaluate_model.py --model-id <id> --data datasets/titanic.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mlforge.persistence.model_store import ModelStore
from mlforge.evaluation.metrics import compute_metrics
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved MLForge model")
    parser.add_argument("--model-id", required=True, help="Saved model ID")
    parser.add_argument("--data", required=True, help="Dataset path (CSV)")
    parser.add_argument("--model-dir", default="models/titanic", help="Model directory")
    parser.add_argument("--target", default=None, help="Target column (auto-detect from metadata)")
    args = parser.parse_args()

    # Load the saved model
    store = ModelStore(model_dir=args.model_dir)
    pipeline, metadata = store.load(args.model_id)

    print(f"Loaded model: {metadata.model_name} ({metadata.model_id})")
    print(f"Task type: {metadata.task_type}")
    print(f"Target: {metadata.target}")

    # Load data
    df = pd.read_csv(args.data)
    target = args.target or metadata.target

    if target not in df.columns:
        print(f"ERROR: Target column '{target}' not found in dataset")
        sys.exit(1)

    y_true = df[target]
    X = df.drop(columns=[target])

    # Predict
    y_pred = pipeline.predict(X)

    # Compute metrics
    y_proba = None
    if metadata.task_type == "classification":
        try:
            y_proba = pipeline.predict_proba(X)
        except Exception:
            pass

    metrics = compute_metrics(y_true, y_pred, metadata.task_type, y_proba)

    print("\n--- Evaluation Results ---")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
