# Quick Start

All commands assume an activated venv (`source venv/bin/activate`) and the
repository root as working directory.

## 1. Classification (Titanic)

```bash
# Validate the config + dataset first (no training)
mlforge validate --config configs/titanic.yaml

# Full training pipeline: profiling -> preprocessing -> 8-model Optuna HPO ->
# leaderboard -> test evaluation -> SHAP report -> MLflow logging -> saved bundle
mlforge train --config configs/titanic.yaml
```

Expected output (verified run): best model **xgboost**,
test accuracy **0.8380**, ROC-AUC **0.8555**. Artifacts land in:

- `models/titanic/<run_id>/` - pipeline joblib, metrics.json, config snapshot,
  feature metadata, training stats, leaderboard.csv
- `reports/titanic/` - EDA, evaluation plots, explainability reports
- `experiments/mlruns/` - the MLflow run

## 2. Regression (California Housing) - config change only

```bash
mlforge train --config configs/california_housing.yaml
```

Expected output (verified run): best model **catboost**, test R2 **0.8446**.

## 3. Inspect and compare

```bash
mlforge compare --config configs/titanic.yaml     # leaderboard of latest run
mlforge evaluate --config configs/titanic.yaml    # re-evaluate saved bundle
mlforge explain --config configs/titanic.yaml     # regenerate explainability
```

## 4. Predict

```bash
mlforge predict --config configs/titanic.yaml \
    -i examples/titanic_samples.json --proba
```

## 5. Serve

```bash
mlforge serve --config configs/titanic.yaml --port 8000
# in another terminal:
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"records": [{"pclass": 3, "sex": "male", "age": 22, "sibsp": 1,
          "parch": 0, "fare": 7.25, "embarked": "S", "class": "Third",
          "who": "man", "adult_male": true, "deck": null,
          "embark_town": "Southampton", "alone": false}]}'
```

## 6. Quick benchmark with reduced budget

```bash
mlforge benchmark --config configs/titanic.yaml --trials 2
```

## 7. Clean generated artifacts

```bash
mlforge clean --config configs/titanic.yaml
```

## Your own dataset

Copy `configs/default.yaml`, point `dataset.source` at your CSV/parquet file,
set `dataset.target`, and run `mlforge train`. Task type, column types,
missing values, and imbalance are detected automatically.
