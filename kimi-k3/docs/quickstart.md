# Quick Start

Five minutes from zero to a trained, explained, deployable model.

## 1. Train on the bundled Titanic dataset

```bash
source venv/bin/activate
automl train --config configs/titanic.yaml
```

The pipeline automatically: loads the CSV, detects task/target/column types, validates data quality, generates EDA artifacts (`reports/eda/`), drops duplicates and leakage columns (Titanic `alive` is auto-dropped), creates stratified train/val/test splits, preprocesses (impute, clip outliers, scale, one-hot encode — fit on train only), tunes every applicable model with Optuna and ranks them on validation, evaluates the best model on the untouched test set (`reports/`), generates SHAP + permutation explanations (`reports/explanations/`), and persists the model bundle (`models/`) with everything logged to MLflow.

## 2. Inspect results

```bash
cat reports/evaluation_report.json
cat reports/leaderboard.csv
cat reports/explanations/explanation_report.md
mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db
```

## 3. Predict on new data

```bash
automl predict --model models/best_model.joblib --input datasets/titanic.csv --output predictions.csv
```

The bundle contains the fitted preprocessor — pass raw rows, no manual feature engineering.

## 4. Explain an existing model

```bash
automl explain --model models/best_model.joblib --data datasets/titanic.csv
```

## 5. Serve over HTTP

```bash
automl serve --model models/best_model.joblib --port 8000
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records": [{"pclass": 3, "sex": "male", "age": 22, "sibsp": 1, "parch": 0, "fare": 7.25, "embarked": "S"}]}'
```

Interactive API docs at `http://localhost:8000/docs`.

## 6. Use your own dataset

Copy a config, point it at your CSV, name the target column — no code changes:

```yaml
# configs/my_dataset.yaml
data:
  path: datasets/my_data.csv
  target_column: churned
```

```bash
automl train --config configs/my_dataset.yaml
```

See [configuration.md](configuration.md) for every option.