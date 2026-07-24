# Extending MLForge

## Adding a new model

One wrapper class + one registry call in `src/mlforge/models/zoo.py`:

```python
from mlforge.models.registry import ModelWrapper, ModelRegistry

class HistGBWrapper(ModelWrapper):
    key = "hist_gradient_boosting"
    name = "HistGradientBoosting"
    task_types = ("classification", "regression")
    is_tree_based = True

    def search_space(self, trial):
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
        }

    def build(self, params, seed, class_weights=None):
        from sklearn.ensemble import (HistGradientBoostingClassifier,
                                      HistGradientBoostingRegressor)
        cls = (HistGradientBoostingClassifier if self.task == "classification"
               else HistGradientBoostingRegressor)
        return cls(random_state=seed, **params)

ModelRegistry.register(HistGBWrapper)
```

Then add the key to `KNOWN_MODELS` in `src/mlforge/core/config.py` so configs
referencing it validate. The trainer, leaderboard, evaluation, explainability,
tracking, persistence, and serving all pick it up automatically.

## Adding a new transformer

Implement a sklearn-compatible transformer (fit/transform +
`get_feature_names_out`) in `src/mlforge/preprocessing/transformers.py` and
wire it into `build_preprocessor()` behind a `FeatureConfig` flag. Keep it
stateless at construction; learn everything in `fit` (leakage safety).

## Adding a builtin dataset

Add a fetcher branch in `src/mlforge/data/loader.py` under the `builtin:`
scheme (fetch → cache to `datasets/` → return DataFrame), then create a
config in `configs/`.

## Adding a CLI command

Add a `@app.command()` function in `src/mlforge/cli.py`; Typer generates help
and argument parsing from the signature.

## Other extension points

- **HPO**: swap the sampler/pruner in `Trainer._tune_model`
  (e.g. `HyperbandPruner`) — Optuna makes this a one-line change.
- **Tracking**: `MLflowTracker` takes the tracking URI from config; point it
  at a remote MLflow server for team use.
- **Metrics**: `hpo.scoring` accepts any sklearn scorer string; add derived
  metrics in `evaluation/evaluator.py`.
- **Serving**: the bundle abstraction is transport-agnostic — batch scoring
  jobs or streaming consumers can `load_bundle()` the same artifact.
