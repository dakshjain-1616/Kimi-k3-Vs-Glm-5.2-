# Architecture Overview

## Pipeline flow

```
YAML config ──> load_config (Pydantic validation)
                    │
                    ▼
            load_dataset (CSV/parquet/builtin, cached in datasets/)
                    │
                    ▼
            DataValidator ── issues/warnings report (fails fast on blockers)
                    │
                    ▼
            DatasetProfiler ── task type, column types, target, imbalance
                    │
                    ▼
            build_preprocessor ── ColumnTransformer from profile + config
                    │
                    ▼
            Trainer ── stratified train/val/test split
                    ├── per model: Optuna TPE study, k-fold CV inside pipeline
                    ├── leaderboard (comparison DataFrame)
                    └── best-model refit on train+val
                    │
                    ▼
            Evaluator ── test metrics + plots (reports/<exp>/evaluation)
                    │
                    ▼
            Explainer ── SHAP + permutation + native importances
                    │
                    ▼
            MLflowTracker ── params, metrics, artifacts, model (mlruns/)
                    │
                    ▼
            save_bundle ── models/<exp>/<run_id>/ (single deployable artifact)
                    │
                    ▼
            CLI predict / FastAPI serving
```

The orchestrator is `src/mlforge/pipeline.py::run_training()`, called by the
`train` and `benchmark` CLI commands.

## Key abstractions

### DatasetProfile (`data/profiler.py`)
Immutable dataclass describing the dataset: task type (classification if the
target is non-numeric or has ≤ 20 unique values), numeric/categorical/boolean/
datetime/high-cardinality column lists, missingness, class imbalance ratio.
Every downstream component consumes the profile instead of re-inspecting data.

### Preprocessor (`preprocessing/`)
A single sklearn `ColumnTransformer` built from the profile:

- numeric → median impute → IQR `OutlierClipper` → scaler
- low-cardinality categorical → most-frequent impute → OneHot (ignore unknown)
- high-cardinality categorical → `FrequencyEncoder` (unseen → 0.0)
- boolean → cast to object → OneHot
- datetime → `DatetimeExpander` (year/month/day/dow/hour)

Because it lives inside the model `Pipeline`, it is re-fit on each CV training
fold — **structural leakage prevention**, not a convention.

### ModelWrapper + ModelRegistry (`models/`)
Each model family is a small wrapper declaring: applicable task types, an
Optuna `search_space(trial)`, and a `build(params, seed, class_weights)`
factory. `ModelRegistry.get_models(task_type, include, exclude)` filters the
zoo. Adding a model touches exactly one new class + one register call.

### Trainer (`training/trainer.py`)
Owns splitting, HPO, comparison, and refit. Determinism: the config seed feeds
numpy, `train_test_split`, `(Stratified)KFold(shuffle=True, random_state=seed)`,
`optuna.samplers.TPESampler(seed=seed)`, and every model's random_state.
Same seed ⇒ byte-identical leaderboard scores (verified).

### Bundle (`registry/bundle.py`)
`models/<experiment>/<run_id>/` containing pipeline.joblib, metrics.json,
config_snapshot.yaml, feature_metadata.json, training_stats.json,
leaderboard.csv. A `latest` pointer file enables `mlforge predict/serve`
without specifying a run id. The FastAPI server loads the same bundle.

### Tracking (`tracking/mlflow_tracker.py`)
Local file store (`experiments/mlruns`). Sets `MLFLOW_ALLOW_FILE_STORE=true`
before importing mlflow (required by mlflow ≥ 3.14) and logs the sklearn
pipeline with cloudpickle serialization (skops rejects custom transformers).

## Error-handling philosophy

- Config errors fail at load time with Pydantic messages (unknown keys rejected).
- Data validation distinguishes blocking issues from warnings.
- Explainability failures are non-fatal (logged, training result still saved).
