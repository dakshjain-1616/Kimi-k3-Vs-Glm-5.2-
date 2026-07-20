# AutoML — Production-Ready ML Automation Framework

[![CI](https://github.com/your-org/automl/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/automl/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reusable framework that takes **any structured/tabular dataset** and runs the complete machine-learning workflow — validation, EDA, feature engineering, model tuning, comparison, evaluation, explainability, persistence, and deployment — with **zero code changes**. Everything is driven by one YAML config.

Built for engineering quality, not leaderboard-chasing: modular, deterministic, tested, and deployable.

## Features

- **Automatic dataset detection** — classification vs regression, numeric / categorical / boolean / datetime / ID columns, target inference, leakage-prone column detection
- **Data validation & EDA** — quality reports, correlation heatmaps, distributions, summary statistics
- **Leakage-safe preprocessing** — imputation, outlier clipping, scaling, encoding, datetime extraction; fitted on train only and serialized *inside* the model bundle
- **9 model families** — logistic/linear regression, random forest, extra trees, gradient boosting, XGBoost, LightGBM, CatBoost, SVM — auto-filtered by task
- **Hyperparameter optimization** — Optuna (TPE/bayesian or random) with a configurable per-model budget
- **Full evaluation suite** — accuracy/precision/recall/F1/ROC-AUC/PR-AUC/confusion matrix or MAE/RMSE/R² + auto-generated plots
- **Explainability** — SHAP (TreeExplainer / KernelExplainer) + permutation importance + markdown report
- **Experiment tracking** — MLflow (params, metrics, artifacts, models) with a SQLite default store
- **Model registry** — joblib bundles with metadata, training stats, and an append-only `registry.json`
- **CLI** — `train`, `evaluate`, `predict`, `compare`, `explain`, `benchmark`, `serve`, `clean`, `validate`
- **Deployment** — FastAPI inference server, Dockerfile, Docker Compose (API + MLflow + PostgreSQL)
- **Deterministic** — one seed controls every RNG; same config + data ⇒ identical results (test-verified)

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e .

automl train --config configs/titanic.yaml
```

Then:

```bash
automl predict  --model models/best_model.joblib --input datasets/titanic.csv --output predictions.csv
automl explain  --model models/best_model.joblib --data datasets/titanic.csv
automl serve    --model models/best_model.joblib --port 8000     # http://localhost:8000/docs
```

Full walkthrough: [docs/quickstart.md](docs/quickstart.md).

## Repository structure

| Directory | Purpose |
|---|---|
| `src/automl/` | The framework package (core pipeline, detection, features, models, tuning, evaluation, explainability, persistence, inference, CLI, API) |
| `configs/` | YAML configs — `default.yaml` plus one per example dataset |
| `datasets/` | Example datasets (titanic, house_prices) |
| `experiments/` | MLflow tracking store (SQLite) |
| `models/` | Saved model bundles, metadata, `registry.json` |
| `notebooks/` | Jupyter walkthroughs |
| `tests/` | Unit, integration, CLI, API, and pipeline tests (45 tests) |
| `docs/` | Installation, quickstart, architecture, configuration, API, deployment, extensibility |
| `scripts/` | Helper scripts (e.g. `run_example.sh`) |
| `reports/` | Generated artifacts: leaderboards, evaluation reports, EDA, SHAP explanations |
| `logs/` | Run logs |
| `docker/` | Dockerfile, docker-compose.yml, .dockerignore |
| `ci/` | GitHub Actions workflow |
| `examples/` | Programmatic usage examples |
| `plans/` | Design/planning documents |

## Example datasets

Works out of the box with the bundled configs — only the `data.path` / `target_column` differ:

| Config | Task | Dataset |
|---|---|---|
| `configs/titanic.yaml` | classification | Titanic survival (bundled) |
| `configs/house_prices.yaml` | regression | California housing, price target (bundled) |
| `configs/adult_income.yaml` | classification | Adult Income |
| `configs/churn.yaml` | classification | Customer Churn |
| `configs/credit_default.yaml` | classification | Credit Default |

Point any config at your own CSV — no code changes required.

## Technology stack (and why)

| Component | Choice | Why |
|---|---|---|
| Data | pandas, numpy | universal tabular standard |
| ML core | scikit-learn | pipeline contract, preprocessing, metrics |
| Boosting | XGBoost, LightGBM, CatBoost | best-in-class complementary GBM implementations |
| Tuning | Optuna | define-by-run search spaces, TPE sampler, pruning |
| Tracking | MLflow | industry standard; params/metrics/artifacts/model logging |
| Explainability | SHAP | exact for trees, model-agnostic fallback |
| Serving | FastAPI + Uvicorn | async, Pydantic validation, auto OpenAPI docs |
| Config | YAML + Pydantic v2 | type-safe, validated, fail-fast |
| CLI | Click | composable, self-documenting |
| Testing | pytest | fixtures + CliRunner + FastAPI TestClient |
| Deployment | Docker + Compose | reproducible, production-standard |

## Documentation

- [Installation](docs/installation.md) · [Quick start](docs/quickstart.md) · [Architecture](docs/architecture.md)
- [Configuration reference](docs/configuration.md) · [HTTP API](docs/api.md) · [Deployment](docs/deployment.md) · [Extensibility](docs/extensibility.md)

## Testing

```bash
pytest tests/ -q    # 45 tests: unit + integration + CLI + API, ~3.5 min
```

## License

MIT — see [LICENSE](LICENSE). Contributions welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
