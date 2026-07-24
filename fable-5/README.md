# MLForge — Production-Ready ML Automation Framework

MLForge is a modular, config-driven ML automation framework for **structured/tabular data**.
It takes any CSV/parquet dataset and runs the complete ML workflow — validation, EDA,
automatic feature/task detection, cleaning, feature engineering, leakage-safe
preprocessing, multi-model training with **Optuna** hyperparameter optimization,
cross-validation, model comparison, evaluation, **SHAP** explainability, **MLflow**
experiment tracking, model persistence, and **FastAPI** deployment — from a single
YAML configuration file.

```
Raw Dataset → Validation → EDA → Auto Feature Detection → Cleaning →
Feature Engineering → Split → Model Selection → Optuna HPO → CV →
Comparison → Evaluation → Explainability → Persistence → Inference → Deployment
```

## Verified Benchmark Results

Both runs use the **same codebase** — only the YAML config differs.

| Dataset | Task | Best Model | Test Metrics |
|---------|------|-----------|--------------|
| Titanic | Binary classification | XGBoost | accuracy **0.8380**, ROC-AUC **0.8555** |
| California Housing | Regression | CatBoost | R² **0.8446**, MAE 0.3006, RMSE 0.4512 |

Same-seed reruns produce **identical leaderboard scores** (deterministic seeding of
splits, CV folds, Optuna TPE sampler, and every model).

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e .            # installs mlforge + the `mlforge` CLI
# or: pip install -r requirements.txt
```

## Quick Start

```bash
# 1. Validate a dataset against a config (schema, missing values, duplicates)
mlforge validate --config configs/titanic.yaml

# 2. Train: full pipeline — profiling, preprocessing, 8-model Optuna HPO,
#    leaderboard, evaluation, SHAP report, MLflow logging, model bundle
mlforge train --config configs/titanic.yaml

# 3. Batch predictions from a saved bundle
mlforge predict --config configs/titanic.yaml -i examples/titanic_samples.json --proba

# 4. Serve the best model over HTTP
mlforge serve --config configs/titanic.yaml --port 8000
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d @examples/titanic_samples_request.json
```

Switching to a regression problem is a **config change only**:

```bash
mlforge train --config configs/california_housing.yaml
```

## CLI Commands

| Command | Purpose |
|---------|---------|
| `train` | Full end-to-end training pipeline from a YAML config |
| `evaluate` | Re-evaluate a saved bundle on the held-out test set |
| `predict` | Batch inference from JSON/CSV input using a saved bundle |
| `compare` | Show the model-comparison leaderboard of a run |
| `explain` | Regenerate SHAP / permutation / native importance reports |
| `benchmark` | Quick train with a reduced trial budget (`--trials N`) |
| `serve` | Launch the FastAPI inference server for a bundle |
| `clean` | Remove generated artifacts (reports, logs, caches) |
| `validate` | Config + dataset validation without training |

Run `mlforge COMMAND --help` for options.

## Repository Structure

| Directory | Purpose |
|-----------|---------|
| `src/mlforge/` | Framework package — see module map below |
| `configs/` | YAML experiment configs (`titanic.yaml`, `california_housing.yaml`, `default.yaml`) |
| `datasets/` | Cached/raw datasets (fetched programmatically; no manual downloads) |
| `experiments/` | MLflow tracking store (`mlruns/`) |
| `models/` | Saved model bundles: `models/<experiment>/<run_id>/` |
| `notebooks/` | Exploratory notebooks |
| `tests/` | Unit + integration + pipeline + CLI + serving tests (pytest) |
| `docs/` | Installation, quickstart, architecture, configuration, extensibility docs |
| `scripts/` | Smoke-test and utility scripts |
| `reports/` | EDA, evaluation, and explainability artifacts per experiment |
| `logs/` | Training/serving logs |
| `docker/` | `Dockerfile`, `docker-compose.yml`, `.env.example` |
| `.github/workflows/` | GitHub Actions workflow (lint + tests + container build) |
| `examples/` | Sample inputs and workflow examples |

### Package Modules (`src/mlforge/`)

| Module | Responsibility |
|--------|----------------|
| `core/` | Pydantic v2 config schemas + YAML loader, logging, global seeding |
| `data/` | Dataset loading (CSV/parquet/builtin fetchers), `DataValidator`, `DatasetProfiler` (auto task/column-type detection), EDA report generator |
| `preprocessing/` | Leakage-safe sklearn transformers (imputation, IQR outlier clipping, frequency/one-hot encoding, datetime expansion, scaling) assembled into a config-driven `ColumnTransformer` |
| `models/` | Model zoo (8 classification + 9 regression wrappers) + `ModelRegistry`; each wrapper declares its own Optuna search space |
| `training/` | `Trainer`: stratified split → per-model Optuna TPE study with k-fold CV → leaderboard → best-model refit on train+val |
| `evaluation/` | Classification (accuracy/precision/recall/F1/ROC-AUC/PR-AUC/confusion matrix) and regression (MAE/RMSE/R²/residuals) metrics + plots |
| `explain/` | SHAP (TreeExplainer with fallback), permutation importance, native importances → markdown report |
| `tracking/` | MLflow local-file tracker (params, metrics, artifacts, models) |
| `registry/` | Model bundle save/load (pipeline joblib, metrics, config snapshot, feature metadata, training stats) |
| `serving/` | FastAPI app: `GET /health`, `GET /model-info`, `POST /predict` |
| `pipeline.py` | `run_training()` orchestrator wiring all stages together |
| `cli.py` | Typer CLI entry point (9 commands) |

## Configuration

Everything is driven by YAML, validated by Pydantic at load time
(unknown keys are rejected with clear errors). Key sections:

```yaml
experiment_name: titanic
seed: 42                      # propagated to splits, CV, Optuna, all models
dataset:
  source: builtin:titanic     # or a CSV/parquet path
  target: survived            # auto-detected task type (classification here)
split: {test_size: 0.2, val_size: 0.1, stratify: true}
features:
  scaling: standard
  outlier_clipping: true
  max_onehot_cardinality: 10  # higher-cardinality cols → frequency encoding
imbalance: {strategy: class_weight}   # or smote (applied inside the pipeline)
hpo: {n_trials: 10, cv_folds: 3, scoring: roc_auc}
models: {include: [], exclude: []}    # empty include = all applicable models
tracking: {experiment: mlforge-titanic}
```

See `docs/configuration.md` for the full reference.

## Design Principles

- **Leakage prevention**: all preprocessing lives inside sklearn `Pipeline`s and is fit
  only on training folds during CV; the fitted pipeline is serialized *with* the model
  so inference is a single artifact.
- **Extensibility**: adding a model = one wrapper class (declaring an Optuna search
  space) + one registry entry. See `docs/extending.md`.
- **Reproducibility**: a single seed controls numpy, splits, CV folds, Optuna's TPE
  sampler, and every model. Config snapshots are logged to MLflow with every run.
- **Config over code**: switching datasets, models, HPO budgets, metrics, or feature
  engineering options never requires source changes.
- **No monolith**: every module has a single responsibility and is unit-tested.

## Technology Stack

| Choice | Why |
|--------|-----|
| scikit-learn Pipelines | Industry-standard leakage-safe composition; serializable |
| XGBoost / LightGBM / CatBoost | Best-in-class tabular learners, CPU-friendly |
| Optuna (TPE) | Bayesian-style HPO with pruning and configurable budgets |
| MLflow (local file store) | Self-contained experiment tracking, no server required |
| SHAP + permutation importance | Complementary global/local explainability |
| Pydantic v2 + YAML | Typed, validated configuration with precise error messages |
| Typer | Modern, self-documenting CLI |
| FastAPI + uvicorn | Async, schema-validated inference serving |

Rejected alternatives: Hydra (heavier than YAML+Pydantic), Ray Tune (overkill for
single-node CPU), MLflow registry server (breaks self-containment).

## Testing

```bash
source venv/bin/activate
pytest -q        # 37 tests: unit, integration, end-to-end pipeline, CLI, serving
```

## Deployment

```bash
# Local
mlforge serve --config configs/titanic.yaml --port 8000

# Docker
cd docker
cp .env.example .env      # set MLFORGE_BUNDLE etc.
docker compose up --build
```

CI (`.github/workflows/ci.yml`) runs lint and the full test suite on pushes and
pull requests, then verifies that the container image builds.

## Contributing and Security

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the local
development workflow. Please report vulnerabilities privately as described in
[SECURITY.md](SECURITY.md).

MLForge is available under the [MIT License](LICENSE).

## Future Extensibility

- New model families (e.g., TabNet, neural nets) via `ModelRegistry` entries
- Additional HPO backends (Hyperband/ASHA pruners are one-line Optuna changes)
- Remote MLflow tracking server / model registry promotion workflow
- Feature stores and streaming inference (the bundle abstraction is transport-agnostic)
- Multi-class and multi-label task support (profiler already detects n_classes)
- Drift monitoring hooks in the serving layer

## Documentation

- [Installation](docs/installation.md)
- [Quick Start](docs/quickstart.md)
- [Architecture Overview](docs/architecture.md)
- [Configuration Reference](docs/configuration.md)
- [API (Serving) Documentation](docs/api.md)
- [Extending MLForge](docs/extending.md)
- [Verification Report](reports/VERIFICATION.md)
