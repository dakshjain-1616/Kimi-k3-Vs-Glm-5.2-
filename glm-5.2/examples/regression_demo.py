"""Example: Regression workflow on synthetic housing data.

This script demonstrates the regression pipeline using synthetic data.

Usage:
    python examples/regression_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from mlforge.config import from_dict
from mlforge.pipeline import MLForgePipeline


def main():
    # Create synthetic regression data
    rng = np.random.RandomState(42)
    n = 200
    sqft = rng.uniform(800, 4000, n)
    bedrooms = rng.randint(1, 6, n)
    bathrooms = rng.randint(1, 4, n)
    age = rng.uniform(0, 50, n)
    neighborhood = rng.choice(["Downtown", "Suburbs", "Riverside"], n)

    # Price depends on features
    price = (
        150 * sqft
        + 20000 * bedrooms
        + 15000 * bathrooms
        - 2000 * age
        + rng.normal(0, 10000, n)
    )

    df = pd.DataFrame({
        "sqft": sqft.round(0),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age.round(1),
        "neighborhood": neighborhood,
        "price": price.round(0),
    })

    print(f"Created synthetic housing dataset: {df.shape}")
    print(df.head())

    # Configure the pipeline for regression
    config = from_dict({
        "seed": 42,
        "data": {
            "target": "price",
            "task": "regression",
            "test_size": 0.2,
        },
        "models": {"models": ["random_forest", "gradient_boosting"]},
        "tuning": {"enabled": False},
        "evaluation": {"cv_folds": 5, "plots": False, "report_dir": "reports/regression_demo"},
        "tracking": {"enabled": False},
        "explainability": {"enabled": False},
        "persistence": {"enabled": False},
        "pipeline": {
            "validate": False, "eda": False, "clean": True, "engineer": True,
            "split": True, "tune": False, "evaluate": True, "explain": False,
            "persist": False, "track": False,
        },
    })

    # Run the pipeline
    print("\n🚀 Running regression pipeline...")
    pipeline = MLForgePipeline(config)
    report = pipeline.run(df=df)

    # Print results
    print("\n" + "=" * 60)
    print("REGRESSION PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Best model: {report.best_model}")
    print(f"Best R²:    {report.best_score:.4f}")

    for result in report.model_results:
        print(f"\n  {result.model_name}:")
        for metric, value in result.test_metrics.items():
            print(f"    {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
