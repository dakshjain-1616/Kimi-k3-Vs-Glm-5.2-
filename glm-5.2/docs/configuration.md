# Configuration Reference

MLForge is fully YAML-driven. All behavior is controlled via config files — no source code changes needed.

## Config Inheritance

Configs can extend other configs using the `extends` key:

```yaml
# configs/examples/titanic.yaml
extends: ../classification.yaml  # Inherits all settings from classification.yaml

data:
  path: datasets/titanic.csv
  target: survived
```

## Full Config Reference

### Top-Level

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `seed` | int | 42 | Global random seed for reproducibility |
| `data` | DataConfig | — | Data loading and splitting settings |
| `features` | FeatureConfig | — | Feature engineering settings |
| `models` | ModelConfig | — | Model selection settings |
| `tuning` | TuningConfig | — | HPO settings |
| `evaluation` | EvaluationConfig | — | Evaluation settings |
| `explainability` | ExplainabilityConfig | — | SHAP + importance settings |
| `tracking` | TrackingConfig | — | MLflow tracking settings |
| `persistence` | PersistenceConfig | — | Model persistence settings |
| `pipeline` | PipelineConfig | — | Which pipeline stages to run |

### DataConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `path` | str | — | Path to dataset file (CSV/Parquet/JSON) |
| `target` | str | — | Target column name |
| `task` | str | auto | Task type: `classification`, `regression`, or `auto` |
| `test_size` | float | 0.2 | Test set proportion |
| `val_size` | float | 0.0 | Validation set proportion (0 = no val split) |
| `random_state` | int | 42 | Split random state |

### FeatureConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `encoding` | str | auto | Encoding strategy: `auto`, `onehot`, `ordinal`, `target`, `frequency` |
| `scaling` | str | auto | Scaling strategy: `auto`, `standard`, `minmax`, `robust`, `none` |
| `selection` | str | none | Feature selection: `none`, `kbest`, `variance`, `correlation`, `model` |
| `imbalance` | str | none | Imbalance handling: `none`, `smote`, `undersample`, `class_weight` |
| `max_cardinality` | int | 30 | Max cardinality for one-hot encoding (above → target/frequency) |

### ModelConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `models` | list | ["random_forest"] | Model names to train. Options: `logistic_regression`, `random_forest`, `xgboost`, `lightgbm`, `catboost`, `extra_trees`, `gradient_boosting`, `svm` |

### TuningConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | true | Enable/disable HPO |
| `n_trials` | int | 20 | Number of Optuna trials per model |
| `cv_folds` | int | 5 | Cross-validation folds during HPO |
| `timeout` | int | 0 | Max seconds per model (0 = no limit) |
| `sampler` | str | tpe | Optuna sampler: `tpe`, `random`, `cmaes` |

### EvaluationConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `cv_folds` | int | 5 | Cross-validation folds for evaluation |
| `plots` | bool | true | Generate evaluation plots |
| `report_dir` | str | reports | Directory for evaluation reports |

### ExplainabilityConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | true | Enable/disable explainability |
| `report_dir` | str | reports | Directory for SHAP plots |
| `max_display` | int | 20 | Max features to display in SHAP plots |

### TrackingConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | false | Enable/disable MLflow tracking |
| `tracking_uri` | str | file:./mlruns | MLflow tracking URI |
| `experiment_name` | str | mlforge | MLflow experiment name |
| `log_models` | bool | true | Log models to MLflow |

### PersistenceConfig

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | true | Enable/disable model persistence |
| `model_dir` | str | models | Directory for saved models |

### PipelineConfig

Controls which pipeline stages run. All default to `true`.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `validate` | bool | true | Run data validation |
| `eda` | bool | true | Generate EDA report |
| `clean` | bool | true | Clean data (missing values, outliers) |
| `engineer` | bool | true | Engineer features |
| `split` | bool | true | Split into train/test |
| `tune` | bool | true | Run HPO |
| `evaluate` | bool | true | Evaluate models |
| `explain` | bool | true | Generate SHAP explanations |
| `persist` | bool | true | Save models |
| `track` | bool | true | Log to MLflow |

## Example Configs

Pre-built configs are available in `configs/`:
- `configs/default.yaml` — General defaults
- `configs/classification.yaml` — Classification defaults
- `configs/regression.yaml` — Regression defaults
- `configs/examples/titanic.yaml` — Titanic classification example
- `configs/examples/adult_income.yaml` — Adult Income classification example
- `configs/examples/house_prices.yaml` — House Prices regression example
