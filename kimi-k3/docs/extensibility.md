# Extensibility Guide

The framework is designed so common extensions never require editing the pipeline.

## Add a new model

1. Create a wrapper in `src/automl/models/` extending `BaseModelWrapper`:

```python
from automl.models.base import BaseModelWrapper

class HistGBWrapper(BaseModelWrapper):
    name = "hist_gradient_boosting"
    supports_classification = True
    supports_regression = True
    is_tree_based = True

    def build(self, params=None, seed=42, task="classification", **kw):
        from sklearn.ensemble import (HistGradientBoostingClassifier,
                                      HistGradientBoostingRegressor)
        cls = HistGradientBoostingClassifier if task == "classification" \
              else HistGradientBoostingRegressor
        return cls(random_state=seed, **(params or {}))

    def optuna_search_space(self, trial):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500),
        }
```

2. Register it in `models/registry.py`:

```python
MODEL_REGISTRY["hist_gradient_boosting"] = HistGBWrapper()
```

It is now tunable, comparable, explainable, and selectable via `training.models` in YAML — with zero pipeline changes.

## Add a preprocessing transformer

Implement the sklearn contract (`fit`/`transform`/`get_feature_names_out`),
then wire it into `features/preprocessing.py: build_preprocessor()`. Custom
transformers must implement `get_feature_names_out` so feature names reach
SHAP reports (see `OutlierClipper` for a minimal example).

## Add a metric

- `evaluation/evaluator.py: compute_metrics()` — add your computation.
- Reference it in config (`tuning.scoring` accepts any sklearn scorer string).

## Add a pipeline stage

Stages are plain methods in `core/pipeline.py` executed in sequence. Insert
your stage, read/write via `PipelineContext`, and log with the `automl`
logger. Because stages share the context object, intermediate artifacts
(splits, preprocessor, leaderboard) are always available.

## Add a CLI command

```python
@app.command()
def my_command(...):
    """Docstring becomes --help text."""
```

Register in `cli/main.py` — Click handles parsing, validation, and help.

## Swap the tracking backend

`core/tracking.py: ExperimentTracker` wraps MLflow. To use a remote server
or PostgreSQL, just change `tracking.tracking_uri` in YAML — no code change.
To replace MLflow entirely, implement the same small interface
(`start/end run`, `log_params`, `log_metrics`, `log_artifacts`, `log_model`).

## Roadmap / future recommendations

- **Time-series support**: `TimeSeriesSplit` CV, lag-feature generator, no shuffling.
- **Distributed tuning**: Optuna's `JournalStorage`/RDB for parallel workers.
- **Model registry promotion**: MLflow Registry stages (staging → production) in the `serve` command.
- **Drift monitoring**: compare inference-time feature distributions to training stats saved in the bundle.
- **Non-tabular data**: the registry pattern extends to text/image wrappers; preprocessing and EDA stages would need task-specific implementations.
- **Feature store integration**: plug a Feast retrieval step into the `load` stage.
