# Configuration Reference

Configs are YAML files validated by Pydantic v2 (`src/mlforge/core/config.py`).
Unknown keys are **rejected** (`extra="forbid"`) with a clear error message.
See `configs/default.yaml` for a template and `configs/titanic.yaml` /
`configs/california_housing.yaml` for working examples.

## Top level

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `experiment_name` | str | required | Names the bundle dir (`models/<name>/`) and reports dir |
| `seed` | int | 42 | Global seed: numpy, splits, CV folds, Optuna sampler, models |

## `dataset`

| Key | Type | Description |
|-----|------|-------------|
| `source` | str | CSV/parquet path, or `builtin:titanic` / `builtin:california_housing` |
| `target` | str | Target column name |
| `task_type` | str? | `classification` / `regression`; auto-detected if omitted |
| `datetime_columns` | list[str] | Columns to parse as datetimes |
| `drop_columns` | list[str] | Columns removed before profiling (e.g. IDs, leakage columns) |

## `split`

| Key | Default | Description |
|-----|---------|-------------|
| `test_size` | 0.2 | Held-out test fraction |
| `val_size` | 0.1 | Validation fraction (of remainder) |
| `stratify` | true | Stratified splits for classification |

## `features`

| Key | Default | Description |
|-----|---------|-------------|
| `scaling` | `standard` | `standard` / `minmax` / `none` |
| `outlier_clipping` | true | IQR clipping on numeric columns |
| `max_onehot_cardinality` | 10 | Above this → frequency encoding |
| `feature_selection` | false | VarianceThreshold wrapper |

## `imbalance`

| Key | Default | Description |
|-----|---------|-------------|
| `strategy` | `class_weight` | `class_weight` / `smote` / `none` (SMOTE runs inside the pipeline, fit-time only) |

## `hpo`

| Key | Default | Description |
|-----|---------|-------------|
| `n_trials` | 10 | Optuna trials per model |
| `timeout` | null | Optional per-study timeout (seconds) |
| `cv_folds` | 3 | k-fold CV inside each trial |
| `scoring` | task default | sklearn scorer name (`roc_auc`, `accuracy`, `r2`, `neg_mean_absolute_error`, ...) |

## `models`

| Key | Default | Description |
|-----|---------|-------------|
| `include` | `[]` | Model keys to train; empty = all applicable for the task |
| `exclude` | `[]` | Model keys to skip |

Valid keys: `logistic_regression`, `linear_regression`, `ridge`,
`random_forest`, `extra_trees`, `gradient_boosting`, `svm`, `xgboost`,
`lightgbm`, `catboost`. Invalid keys fail config validation.

## `tracking`

| Key | Default | Description |
|-----|---------|-------------|
| `enabled` | true | MLflow logging on/off |
| `experiment` | experiment_name | MLflow experiment name |
| `tracking_dir` | `experiments/mlruns` | Local MLflow file store |

## `output`

| Key | Default | Description |
|-----|---------|-------------|
| `models_dir` | `models` | Bundle root |
| `reports_dir` | `reports` | Reports root |

## Example: switching task without code changes

`configs/california_housing.yaml` differs from `configs/titanic.yaml` only in
`dataset.source`, `dataset.target`, `hpo.scoring: r2`, and the model list —
the framework auto-detects regression and switches metrics, plots, model zoo
and explainers accordingly.
