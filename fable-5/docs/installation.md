# Installation

## Requirements

- Python ≥ 3.10 (developed and verified on 3.12)
- Linux/macOS (Windows via WSL recommended)
- ~2 GB disk for dependencies; no GPU required (all models are CPU-friendly)

## From source (recommended)

```bash
git clone <repo-url> mlforge && cd mlforge
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

This installs the `mlforge` package in editable mode and exposes the `mlforge`
console command (defined in `pyproject.toml`).

Verify:

```bash
mlforge --help          # should list 9 commands
pytest -q               # should pass with 0 failures
```

## Dependencies

Core: pandas, numpy, scikit-learn, xgboost, lightgbm, catboost, imbalanced-learn.
HPO: optuna. Tracking: mlflow. Explainability: shap. Serving: fastapi, uvicorn.
Config/CLI: pydantic v2, pyyaml, typer. Plots: matplotlib, seaborn.

Pinned versions are in `requirements.txt`.

## Notes

- MLflow ≥ 3.14 requires `MLFLOW_ALLOW_FILE_STORE=true` for the local file
  backend; MLForge sets this automatically before importing mlflow
  (`src/mlforge/tracking/mlflow_tracker.py`).
- Datasets used in examples (Titanic, California Housing) are fetched
  programmatically and cached in `datasets/` — no manual download or API keys.
