"""Example: Train models on the Titanic dataset using the Python API.

This script demonstrates the full MLForge workflow:
  1. Load config from YAML
  2. Run the full pipeline (detect → clean → engineer → split → tune → evaluate → explain → persist)
  3. Print results

Usage:
    python examples/train_titanic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add src to path if running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mlforge.config import load_config
from mlforge.pipeline import MLForgePipeline


def main():
    # Load the Titanic config
    config_path = Path(__file__).resolve().parent.parent / "configs" / "examples" / "titanic.yaml"
    print(f"Loading config from: {config_path}")
    config = load_config(str(config_path))

    # Create and run the pipeline
    print("\n🚀 Starting MLForge pipeline...")
    pipeline = MLForgePipeline(config)
    report = pipeline.run()

    # Print results
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Task type:      {report.task_type}")
    print(f"Target:         {report.target}")
    print(f"Samples:        {report.n_samples}")
    print(f"Features:       {report.n_features}")
    print(f"Elapsed:        {report.elapsed_seconds:.1f}s")
    print(f"Best model:     {report.best_model}")
    print(f"Best score:     {report.best_score:.4f}")

    print("\n--- Model Results ---")
    for result in report.model_results:
        print(f"\n  {result.model_name}:")
        print(f"    CV score:      {result.cv_score:.4f}")
        print(f"    Best params:   {result.best_params}")
        print(f"    Test metrics:")
        for metric, value in result.test_metrics.items():
            print(f"      {metric}: {value:.4f}")
        if result.model_id:
            print(f"    Model ID:      {result.model_id}")

    print("\n✅ Done! Check models/ and reports/ for artifacts.")


if __name__ == "__main__":
    main()
