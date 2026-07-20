# Installation Guide

## Prerequisites

- Python 3.11 or 3.12 (3.12 recommended)
- Linux/macOS (Windows via WSL2)
- ~2 GB disk for the virtual environment
- Optional: Docker + Docker Compose for containerized deployment

## Quick install

```bash
git clone <repo-url> AutoML
cd AutoML

python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -e .          # installs the package + all runtime dependencies
pip install -e ".[dev]"   # optional: test tooling (pytest, coverage)
```

The editable install registers the `automl` console script:

```bash
automl --help
```

## Verifying the installation

```bash
# run the test suite (fast, uses synthetic data only)
pytest tests/ -q

# run the full pipeline on the bundled Titanic dataset
automl train --config configs/titanic.yaml
```

A successful Titanic run finishes in ~1–2 minutes on a laptop CPU and writes:

- `models/best_model.joblib` — serialized model + preprocessor bundle
- `reports/` — leaderboard, evaluation report, EDA, SHAP explanations
- `experiments/mlflow.db` — MLflow tracking store (view with `mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db`)

## Dependencies

All dependencies are pinned loosely (`>=`) in `requirements.txt` / `pyproject.toml`:

| Package | Purpose |
|---|---|
| pandas, numpy | data manipulation |
| scikit-learn | preprocessing, models, metrics |
| xgboost, lightgbm, catboost | gradient boosting models |
| optuna | hyperparameter optimization |
| mlflow | experiment tracking + model logging |
| shap | explainability |
| fastapi, uvicorn | inference server |
| click | CLI |
| pydantic v2, PyYAML | configuration |
| matplotlib, seaborn | plots |
| imbalanced-learn | optional class-imbalance resampling |

## Troubleshooting

- **CatBoost build issues**: install a binary wheel (`pip install catboost --only-binary :all:`).
- **LightGBM on macOS**: requires `libomp` (`brew install libomp`).
- **MLflow deprecation warning about filesystem store**: the framework already defaults to the SQLite store (`sqlite:///experiments/mlflow.db`). Use a remote URI (PostgreSQL, MLflow server) for team use.
- **No display / headless servers**: all plots use the `Agg` matplotlib backend; no X server is required.
