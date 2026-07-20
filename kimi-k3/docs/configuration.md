# Configuration Reference

All behavior is controlled by a single YAML file parsed into the Pydantic `AutoMLConfig` model. Unknown keys are rejected; invalid values fail fast with a clear error.

```bash
automl train --config configs/my_config.yaml
```

## Full annotated example

```yaml
# ── Reproducibility ──────────────────────────────────────────────
random_seed: 42            # drives every RNG in the framework

# ── Data ─────────────────────────────────────────────────────────
data:
  path: datasets/titanic.csv   # CSV path (required)
  target_column: survived      # target; omit to auto-detect by name
  task: classification         # classification | regression | null (auto)
  test_size: 0.15              # fraction held out for final evaluation
  val_size: 0.15               # fraction used for model comparison
  stratify: true               # stratified splits (classification)

# ── Feature engineering ──────────────────────────────────────────
feature_engineering:
  handle_missing: true         # impute NaNs (median numeric / mode categorical)
  clip_outliers: true          # IQR-clip numeric outliers (fit on train only)
  scale_numeric: true          # StandardScaler
  drop_id_columns: true        # drop ID-like high-uniqueness columns
  encode_categorical: onehot   # onehot | ordinal
  extract_datetime: true       # year/month/day/dow from datetime columns
  feature_selection: false     # variance/correlation filtering

# ── Hyperparameter optimization (Optuna) ─────────────────────────
tuning:
  enabled: true
  strategy: bayesian           # bayesian (TPE) | random
  n_trials: 25                 # budget PER MODEL — lower = faster
  cv_folds: 3                  # folds inside each trial
  scoring: roc_auc             # optimization objective
  timeout: null                # optional global timeout in seconds

# ── Training / comparison ────────────────────────────────────────
training:
  models:                      # subset of the registry; omit = all applicable
    - logistic_regression
    - random_forest
    - xgboost
    - lightgbm
    - catboost
    - extra_trees
    - gradient_boosting
    - svm
  cv_folds: 5

# ── Evaluation ───────────────────────────────────────────────────
evaluation:
  metrics: []                  # empty = full suite for the task
  generate_plots: true         # confusion matrix / ROC / PR / residuals

# ── Explainability ───────────────────────────────────────────────
explainability:
  enabled: true
  shap_sample_size: 500        # cap for SHAP background/sample (speed)
  permutation_repeats: 10

# ── Experiment tracking (MLflow) ─────────────────────────────────
tracking:
  enabled: true
  tracking_uri: sqlite:///experiments/mlflow.db   # SQLite default; use
                                   # postgresql://... or http://... for teams
  experiment_name: titanic

# ── Output locations ─────────────────────────────────────────────
output:
  models_dir: models
  reports_dir: reports
  logs_dir: logs
```

## Model registry names

| Name | Classification | Regression |
|---|:---:|:---:|
| `logistic_regression` | ✓ | |
| `linear_regression` | | ✓ |
| `random_forest` | ✓ | ✓ |
| `extra_trees` | ✓ | ✓ |
| `gradient_boosting` | ✓ | ✓ |
| `xgboost` | ✓ | ✓ |
| `lightgbm` | ✓ | ✓ |
| `catboost` | ✓ | ✓ |
| `svm` | ✓ | ✓ |

The pipeline automatically skips models not applicable to the detected task. Requesting an unknown name fails fast with a `KeyError` listing valid options.

## Environment overrides

- `AUTOML_MODEL_PATH` — model bundle path used by the API server (`automl serve` sets it automatically).
- Standard MLflow env vars (`MLFLOW_TRACKING_URI`, …) are respected by the MLflow client.

## Validated rules (examples)

- `random_seed` must be ≥ 0
- `data.path` is required
- `task` must be `classification`, `regression`, or omitted
- `tuning.strategy` must be `bayesian` or `random`

Invalid configs raise `ConfigError` with the exact offending field.
