"""Programmatic end-to-end example: Titanic classification.

Usage:
    source venv/bin/activate
    python examples/example_train.py

Equivalent to: automl train --config configs/titanic.yaml
"""

from automl.core.pipeline import run_pipeline


def main() -> None:
    ctx = run_pipeline("configs/titanic.yaml")

    print("\n=== Leaderboard ===")
    print(ctx.comparison["leaderboard"].to_string(index=False))

    print("\n=== Test metrics (best model: %s) ===" % ctx.comparison["best_model_name"])
    for k, v in ctx.test_metrics.items():
        print(f"  {k}: {v}")

    print(f"\nModel bundle: {ctx.model_path}")
    print("Next: automl serve --model", ctx.model_path)


if __name__ == "__main__":
    main()
