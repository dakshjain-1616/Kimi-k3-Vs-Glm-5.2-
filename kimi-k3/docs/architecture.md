# Architecture Overview

## Design philosophy

1. **Configuration over code** — every behavior (models, tuning budget, preprocessing choices, seeds, metrics) lives in a YAML file validated by Pydantic. Changing behavior never requires editing source.
2. **Stage-based pipeline** — the end-to-end workflow is a linear sequence of small, independently testable stages orchestrated by `core/pipeline.py: run_pipeline()`. Each stage reads from / writes to a shared `PipelineContext`.
3. **Registry pattern for models** — models are self-describing wrappers registered in `models/registry.py`. The pipeline asks the registry "which models apply to this task?" — adding a new model never touches pipeline code.
4. **Determinism by default** — a single `random_seed` in config drives every RNG (numpy, sklearn, Optuna, splits). Same config + same data ⇒ bit-identical metrics (verified by `test_pipeline_deterministic`).
5. **Fail fast** — config is validated by Pydantic at load; data assumptions are validated before training; inference validates the input schema against training-time metadata.

## Pipeline flow

```
Raw CSV
  │
  ▼
load ────────────── read CSV into DataFrame
  ▼
detect ──────────── task (clf/reg), target, column types, IDs, cardinality
  ▼
validate ────────── data-quality findings → reports/validation_report.json
  ▼
eda ─────────────── plots + summary stats → reports/eda/
  ▼
clean ───────────── drop duplicates, leakage columns
  ▼
split ───────────── train / val / test (stratified for classification)
  ▼
preprocess ─────── ColumnTransformer fit on TRAIN ONLY (no leakage)
  ▼
compare ─────────── for each applicable model: Optuna tuning → fit → val metric → leaderboard
  ▼
evaluate ────────── best model on test set: full metrics + plots → reports/
  ▼
explain ─────────── SHAP (TreeExplainer / KernelExplainer) + permutation → reports/explanations/
  ▼
persist ─────────── joblib bundle + metadata + registry.json → models/; MLflow logs everything
```

## Module map (`src/automl/`)

| Module | Responsibility |
|---|---|
| `core/` | config (Pydantic), pipeline orchestrator, MLflow tracker, exceptions, logging, utils (seeding) |
| `detection/` | automatic task / target / column-type detection |
| `validation/` | data-quality checks and reports |
| `eda/` | automatic exploratory analysis artifacts |
| `features/` | sklearn-compatible transformers (imputation, outlier clipping, encoding, scaling, datetime extraction), split logic, imbalance handling, feature selection |
| `models/` | `BaseModelWrapper` interface + registry of 9 wrappers (both task types) |
| `tuning/` | Optuna integration (TPE / random), per-model search spaces |
| `cross_validation/` | reproducible CV utilities |
| `comparison/` | leaderboard generation and best-model selection |
| `evaluation/` | metric computation + auto-generated plots |
| `explainability/` | SHAP + permutation importance + markdown report |
| `persistence/` | model bundle save/load, metadata, `registry.json` |
| `inference/` | `Predictor`: raw-rows → predictions with schema validation |
| `cli/` | Click commands (train, evaluate, predict, compare, explain, benchmark, serve, clean, validate) |
| `api/` | FastAPI app factory (`/health`, `/metadata`, `/predict`) |

## Key engineering decisions

- **Preprocessing is a fitted artifact**: the `ColumnTransformer` is fit on the training split only and saved *inside* the model bundle. Inference therefore applies identical transformations to raw data, eliminating train/serve skew.
- **Leakage prevention is structural, not advisory**: splits happen before any fitting; the leakage guard (columns bijective with the target) runs in the `clean` stage; a test proves train-fit vs full-fit scaler statistics differ.
- **Model wrappers are task-aware**: one registry entry per model family; `wrapper.build(seed=..., task=...)` returns the correct sklearn-compatible estimator. Optuna search spaces live next to the model definition.
- **SHAP strategy by model class**: exact `TreeExplainer` for tree models; `KernelExplainer` with a k-means-summarized background (bounded to 100 samples) for everything else; permutation importance always computed as a model-agnostic baseline. If SHAP fails, the stage degrades gracefully to permutation-only with a warning.
- **MLflow flavor-aware logging**: models are logged with their native flavor (`mlflow.lightgbm`, `mlflow.xgboost`, …) with an sklearn fallback — avoids skops untrusted-type errors for booster internals. Tracking defaults to a SQLite backend store (filesystem store is deprecated in modern MLflow).
- **Custom transformers implement `get_feature_names_out`** so feature names propagate through the `ColumnTransformer` into SHAP reports and importance tables.

## Data contracts

- **FeatureMetadata** (`detection`): task, target, typed column lists, cardinality, missing fractions, dropped columns — serialized into the model bundle so inference can validate raw input.
- **Model bundle** (`persistence`): `{model, preprocessor, metadata, metrics, best_params, config, training_stats}` in one joblib file + human-readable `*_metadata.json` + append-only `registry.json`.
- **Reports**: machine-readable JSON (`evaluation_report.json`, `validation_report.json`) alongside human-readable CSV/PNG/MD.

## Determinism

`core/utils.py: set_global_seed()` seeds numpy, Python `random`, and propagates the seed into every estimator (`random_state=`), Optuna samplers, and all splits. Re-running the same config yields identical leaderboards and test metrics (asserted in tests).
