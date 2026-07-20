# Getting Started

## Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Install from source

```bash
git clone https://github.com/mlforge/mlforge.git
cd mlforge

python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -e ".[dev]"
```

### Verify installation

```bash
python -c "import mlforge; print('MLForge installed successfully')"
mlforge --help
```

## Your First Run

### 1. Prepare a dataset

MLForge works with CSV, Parquet, and JSON files. For this guide, we'll use the Titanic dataset (included in `datasets/titanic.csv`).

### 2. Create a config file

```yaml
# configs/examples/titanic.yaml
extends: ../classification.yaml

data:
  path: datasets/titanic.csv
  target: survived
  task: classification
  test_size: 0.2

models:
  models:
    - random_forest
    - lightgbm

tuning:
  enabled: true
  n_trials: 10

persistence:
  enabled: true
  model_dir: models/titanic
```

### 3. Train

```bash
mlforge train --config configs/examples/titanic.yaml
```

This will:
- Load and validate the dataset
- Detect column types and task type
- Clean missing values and outliers
- Engineer features (encoding, scaling, selection)
- Split into train/test sets
- Tune hyperparameters with Optuna
- Train and cross-validate each model
- Evaluate on the test set
- Generate SHAP explanations
- Save the model to `models/titanic/`
- Log everything to MLflow (if enabled)

### 4. Evaluate

```bash
mlforge evaluate --model-id <model_id> --data datasets/titanic.csv --model-dir models/titanic
```

### 5. Predict

```bash
mlforge predict --model-id <model_id> --data datasets/titanic.csv --model-dir models/titanic
```

### 6. Serve

```bash
mlforge serve --model-dir models/titanic --port 8000
```

## Using the Python API

```python
from mlforge.config import load_config
from mlforge.pipeline import MLForgePipeline

# Load config
config = load_config("configs/examples/titanic.yaml")

# Run full pipeline
pipeline = MLForgePipeline(config)
report = pipeline.run()

# Access results
print(f"Task type: {report.task_type}")
print(f"Best model: {report.best_model}")
print(f"Best score: {report.best_score}")

for result in report.model_results:
    print(f"\n{result.model_name}:")
    print(f"  CV score: {result.cv_score}")
    print(f"  Test metrics: {result.test_metrics}")
    print(f"  Model ID: {result.model_id}")
```

## Next Steps

- [Configuration Reference](configuration.md) — Learn all config options
- [CLI Reference](cli-reference.md) — All CLI commands
- [Serving Guide](serving.md) — Deploy models with FastAPI
- [Architecture](architecture.md) — Understand the framework design
