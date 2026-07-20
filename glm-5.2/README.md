# MLForge — Production-Ready ML Automation Framework

> **Forge ML models with minimal config.** MLForge automates the full ML workflow on tabular data: data validation → EDA → feature detection → cleaning → feature engineering → model selection → HPO → CV → comparison → evaluation → explainability → persistence → inference → deployment.

[![CI](https://github.com/mlforge/mlforge/actions/workflows/ci.yml/badge.svg)](https://github.com/mlforge/mlforge/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## ✨ Features

- **Fully Config-Driven**: Switch datasets, models, metrics, and pipeline stages via YAML — no source code changes needed.
- **8 Model Types**: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Extra Trees, Gradient Boosting, SVM.
- **Auto-Detection**: Automatically detects classification vs regression, column types (numerical/categorical/boolean/datetime), and missing value patterns.
- **Leak-Proof Preprocessing**: sklearn `Pipeline` + `ColumnTransformer` fit on train only — no data leakage.
- **HPO with Optuna**: Configurable hyperparameter search spaces per model with Optuna-based optimization.
- **Comprehensive Evaluation**: Classification (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix) + regression (MAE, RMSE, R², MAPE) with auto-visualizations.
- **Explainability**: SHAP (TreeExplainer/LinearExplainer/KernelExplainer with automatic fallback) + permutation importance.
- **MLflow Tracking**: Logs params, metrics, artifacts, and models to MLflow.
- **Model Persistence**: Joblib pipeline + JSON metadata for reproducible inference.
- **FastAPI Serving**: Production-ready inference server with `/health`, `/models`, `/predict` endpoints.
- **CLI**: Click-based CLI with 9 commands: `train`, `evaluate`, `predict`, `compare`, `explain`, `benchmark`, `serve`, `clean`, `validate`.
- **Docker Ready**: Multi-stage Dockerfile + docker-compose with MLflow tracking server.
- **Reproducible**: Global seeding (random, numpy, sklearn, xgboost, lightgbm, catboost, optuna).

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/mlforge/mlforge.git
cd mlforge

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install the package
pip install -e ".[dev]"
```

## 🚀 Quick Start

### 1. Train a model

```bash
# Using the CLI
mlforge train --config configs/examples/titanic.yaml

# Or using Python
python -m mlforge train --config configs/examples/titanic.yaml
```

### 2. Evaluate a saved model

```bash
mlforge evaluate --model-id <model_id> --data datasets/titanic.csv --model-dir models/titanic
```

### 3. Make predictions

```bash
mlforge predict --model-id <model_id> --data datasets/titanic.csv --model-dir models/titanic
```

### 4. Explain a model (SHAP + permutation importance)

```bash
mlforge explain --model-id <model_id> --data datasets/titanic.csv --model-dir models/titanic
```

### 5. Serve a model via FastAPI

```bash
mlforge serve --model-dir models/titanic --port 8000
```

Then test the endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"pclass": 3, "sex": "male", "age": 22.0, "fare": 7.25}}'
```

### 6. Run the full pipeline in Python

```python
from mlforge.config import load_config
from mlforge.pipeline import MLForgePipeline

# Load config
config = load_config("configs/examples/titanic.yaml")

# Run the full pipeline
pipeline = MLForgePipeline(config)
report = pipeline.run()

# Access results
for result in report.model_results:
    print(f"{result.model_name}: {result.test_metrics}")
```

## 📁 Project Structure

```
mlforge/
├── src/mlforge/           # Core framework package
│   ├── config.py          # YAML → typed dataclasses
│   ├── utils.py           # Logging, seeding, IO helpers
│   ├── pipeline.py        # Full workflow orchestrator
│   ├── cli.py             # Click-based CLI
│   ├── data/              # Data layer (loader, detector, validator, EDA, cleaner, splitter)
│   ├── features/          # Feature engineering (encoding, scaling, selection, imbalance)
│   ├── models/            # Model layer (base, registry, factory, classifiers, regressors)
│   ├── tuning/            # HPO with Optuna
│   ├── evaluation/        # Metrics + visualizer
│   ├── explainability/    # SHAP + permutation importance
│   ├── tracking/          # MLflow tracking
│   ├── persistence/       # Model store + metadata
│   └── serving/           # FastAPI serving layer
├── configs/               # YAML configs (default, classification, regression, examples)
├── tests/                 # Unit, integration, pipeline tests
├── docker/                # Dockerfile + docker-compose
├── .github/workflows/     # CI pipeline
├── docs/                  # Documentation
├── examples/              # Example scripts
├── scripts/               # Utility scripts
└── datasets/              # Sample datasets
```

## 🏗️ Architecture

MLForge uses a layered architecture with clear separation of concerns:

| Layer | Responsibility |
|-------|---------------|
| **Config** | YAML → typed dataclasses (no hardcoded values) |
| **Data** | Loading, auto-detection, validation, EDA, cleaning, splitting |
| **Feature** | Encoding, scaling, selection, imbalance — composed into leak-proof sklearn Pipeline |
| **Model** | Uniform ModelWrapper abstraction over 8 algorithms with registry + factory |
| **Tuning** | Optuna-based HPO with configurable budgets + per-model search spaces |
| **Evaluation** | Full metrics + auto-visualizations for classification and regression |
| **Explainability** | SHAP + permutation importance with automatic fallback |
| **Tracking** | MLflow integration (params, metrics, artifacts, models) |
| **Persistence** | Joblib pipeline + JSON metadata |
| **Serving** | FastAPI inference server with Pydantic schemas |
| **CLI** | Click-based: 9 commands for the full workflow |

**Design patterns**: Strategy (pluggable steps), Factory (model creation), Registry (models), Dependency injection (config-driven).

See [docs/architecture.md](docs/architecture.md) for details.

## ⚙️ Configuration

MLForge is fully YAML-driven. Create a config file:

```yaml
# configs/my_dataset.yaml
extends: ../classification.yaml

data:
  path: datasets/my_data.csv
  target: label
  task: classification
  test_size: 0.2

models:
  models:
    - random_forest
    - xgboost
    - lightgbm

tuning:
  enabled: true
  n_trials: 20
  cv_folds: 5

evaluation:
  cv_folds: 5
  plots: true
  report_dir: reports/my_dataset

tracking:
  enabled: true
  tracking_uri: file:./mlruns

explainability:
  enabled: true

persistence:
  enabled: true
  model_dir: models/my_dataset

pipeline:
  validate: true
  eda: true
  clean: true
  engineer: true
  split: true
  tune: true
  evaluate: true
  explain: true
  persist: true
  track: true
```

See [docs/configuration.md](docs/configuration.md) for the full config reference.

## 🖥️ CLI Reference

| Command | Description |
|---------|-------------|
| `mlforge train --config <path>` | Train models with full pipeline |
| `mlforge evaluate --model-id <id> --data <path>` | Evaluate a saved model |
| `mlforge predict --model-id <id> --data <path>` | Make predictions |
| `mlforge compare --model-dir <path>` | Compare all saved models |
| `mlforge explain --model-id <id> --data <path>` | SHAP + permutation importance |
| `mlforge benchmark --config <path>` | Benchmark multiple models |
| `mlforge serve --model-dir <path> --port 8000` | Start FastAPI server |
| `mlforge clean --all` | Remove generated artifacts |
| `mlforge validate --config <path>` | Validate dataset schema |

See [docs/cli-reference.md](docs/cli-reference.md) for full options.

## 🐳 Docker

```bash
# Build and run with docker-compose
docker-compose -f docker/docker-compose.yml up --build

# Or build manually
docker build -t mlforge -f docker/Dockerfile .
docker run -p 8000:8000 -v $(pwd)/models:/app/models mlforge
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=mlforge --cov-report=term-missing
```

## 📚 Documentation

- [Getting Started](docs/getting-started.md)
- [Configuration Reference](docs/configuration.md)
- [CLI Reference](docs/cli-reference.md)
- [Serving Guide](docs/serving.md)
- [Architecture](docs/architecture.md)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
