"""Quickstart notebook (Python version) - MLForge in 5 minutes.

Run: /usr/bin/python3 notebooks/quickstart.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np, pandas as pd
from mlforge.config import from_dict
from mlforge.pipeline import MLForgePipeline
from mlforge.models.factory import ModelFactory
from mlforge.data.detector import ColumnDetector, TaskDetector


def main():
    print("=" * 60)
    print("MLForge Quickstart")
    print("=" * 60)

    print("\n1. Creating synthetic classification dataset...")
    rng = np.random.RandomState(42)
    n = 200
    df = pd.DataFrame({
        "age": rng.uniform(18, 70, n).round(1),
        "income": rng.uniform(20000, 120000, n).round(0),
        "city": rng.choice(["NYC", "LA", "Chicago"], n),
        "is_member": rng.choice([True, False], n),
        "score": rng.normal(50, 15, n).round(1),
    })
    logit = 0.02 * (df["income"] - 70000) / 1000 + 0.03 * (df["score"] - 50)
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    print(f"   Dataset shape: {df.shape}")

    print("\n2. Auto-detecting column types and task type...")
    col_det = ColumnDetector()
    detection = col_det.detect(df, target="target")
    print(f"   Numerical: {detection.numerical}")
    print(f"   Categorical: {detection.categorical}")
    print(f"   Boolean: {detection.boolean}")
    task_det = TaskDetector()
    task = task_det.detect(df, target="target")
    print(f"   Detected task: {task}")

    print("\n3. Available models:")
    for m in ModelFactory.available_models("classification"):
        print(f"   - {m}")

    print("\n4. Running MLForge pipeline...")
    config = from_dict({
        "seed": 42,
        "data": {"target": "target", "task": "classification", "test_size": 0.2},
        "models": {"models": ["random_forest", "lightgbm"]},
        "tuning": {"enabled": False},
        "evaluation": {"cv_folds": 5, "plots": False, "report_dir": "/tmp/mlforge_quickstart"},
        "tracking": {"enabled": False},
        "explainability": {"enabled": False},
        "persistence": {"enabled": False},
        "pipeline": {"validate": False, "eda": False, "clean": True, "engineer": True,
                      "split": True, "tune": False, "evaluate": True, "explain": False,
                      "persist": False, "track": False},
    })
    pipeline = MLForgePipeline(config)
    report = pipeline.run(df=df)

    print("\n5. Results:")
    print(f"   Best model: {report.best_model}")
    print(f"   Best score: {report.best_score:.4f}")
    for result in report.model_results:
        print(f"\n   {result.model_name}:")
        for metric, value in result.test_metrics.items():
            print(f"     {metric}: {value:.4f}")
    print("\nQuickstart complete!")


if __name__ == "__main__":
    main()
