# Architecture

MLForge uses a layered architecture with clear separation of concerns. Each layer is a separate module with a well-defined interface, making the framework modular, extensible, and maintainable.

## Layered Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        CLI Layer                            │
│  (cli.py — Click-based: train, evaluate, predict, serve...)  │
├─────────────────────────────────────────────────────────────┤
│                    Orchestration Layer                       │
│  (pipeline.py — MLForgePipeline: full workflow coordinator) │
├──────────────┬──────────────┬──────────────┬────────────────┤
│   Config     │    Data      │   Feature    │    Model       │
│   Layer      │    Layer     │    Layer     │    Layer       │
│ (config.py)  │ (data/)      │ (features/)  │ (models/)      │
├──────────────┼──────────────┼──────────────┼────────────────┤
│   Tuning     │ Evaluation   │ Explainability│  Tracking     │
│   Layer      │   Layer      │    Layer      │   Layer       │
│ (tuning/)    │ (evaluation/)│(explainability/│ (tracking/) │
├──────────────┴──────────────┴──────────────┴────────────────┤
│              Persistence + Serving Layers                    │
│  (persistence/ — ModelStore + metadata)                      │
│  (serving/ — FastAPI inference server)                       │
└─────────────────────────────────────────────────────────────┘
```

## Layer Details

### 1. Config Layer (`config.py`)

Converts YAML files into typed dataclasses. Each config section is a separate dataclass:
- `DataConfig` — dataset path, target, task type, split ratios
- `FeatureConfig` — encoding, scaling, selection, imbalance strategies
- `ModelConfig` — list of model names to train
- `TuningConfig` — HPO settings (n_trials, cv_folds, sampler)
- `EvaluationConfig` — metrics, plots, report directory
- `TrackingConfig` — MLflow URI, experiment name
- `PersistenceConfig` — model directory
- `PipelineConfig` — which stages to run (flags)
- `MLForgeConfig` — aggregator combining all sub-configs

Supports config inheritance via the `extends` key.

### 2. Data Layer (`data/`)

- **Loader** (`loader.py`): Loads CSV/Parquet/JSON files with auto dtype inference.
- **Detector** (`detector.py`): Auto-detects column types (numerical, categorical, boolean, datetime) and task type (classification vs regression) based on target cardinality, dtype, and unique ratio.
- **Validator** (`validator.py`): Schema validation, duplicate detection, empty/constant columns, leakage-risk columns.
- **EDA** (`eda.py`): Generates EDA reports — distributions, correlations, missing-value heatmaps, target distribution.
- **Cleaner** (`cleaner.py`): Missing value handling (mean/median/mode/KNN/flag), outlier detection (IQR/isolation forest), duplicate removal.
- **Splitter** (`splitter.py`): Train/val/test split with stratification for classification.

### 3. Feature Layer (`features/`)

- **Encoding** (`encoding.py`): OneHot, Ordinal, Target, Frequency encoders — auto-selected based on cardinality.
- **Scaling** (`scaling.py`): Standard, MinMax, Robust, None — auto-selected.
- **Selection** (`selection.py`): SelectKBest, variance threshold, correlation filter, model-based.
- **Imbalance** (`imbalance.py`): SMOTE, RandomUnderSampler, class_weight.
- **Engine** (`engine.py`): `FeatureEngineer` composes all into a sklearn `Pipeline` + `ColumnTransformer`, fit on train only to prevent leakage. Includes `BoolCaster` for boolean→Int64 conversion.

### 4. Model Layer (`models/`)

- **Base** (`base.py`): `ModelWrapper` ABC providing uniform interface (`fit`, `predict`, `predict_proba`, `get_params`, `set_params`, `feature_importances_`).
- **Registry** (`registry.py`): Maps model names → wrapper classes, tagged with supported task types.
- **Classifiers** (`classifiers.py`): 8 classification wrappers (LR, RF, XGBoost, LightGBM, CatBoost, ExtraTrees, GBM, SVM).
- **Regressors** (`regressors.py`): 8 regression wrappers.
- **Factory** (`factory.py`): `ModelFactory.create(name, task_type, params)` — creates model instances by name.

### 5. Tuning Layer (`tuning/`)

- **Search Space** (`search_space.py`): Per-model hyperparameter search spaces as functions returning Optuna trial suggestions.
- **Optuna Tuner** (`optuna_tuner.py`): Creates Optuna study, defines objective using cross_val_score, optimizes, returns best params.

### 6. Evaluation Layer (`evaluation/`)

- **Metrics** (`metrics.py`): Classification (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) + regression (MAE, RMSE, R², MAPE).
- **Classifier Eval** (`classifier_eval.py`): Full classification evaluation report.
- **Regressor Eval** (`regressor_eval.py`): Full regression evaluation report.
- **Visualizer** (`visualizer.py`): Confusion matrix, ROC curve, PR curve, residual plots, prediction-vs-actual.

### 7. Explainability Layer (`explainability/`)

- **SHAP Explainer** (`shap_explainer.py`): Auto-selects TreeExplainer/LinearExplainer/KernelExplainer based on model type. Generates summary, bar, and waterfall plots.
- **Importance** (`importance.py`): Feature importance extraction + permutation importance with sklearn.

### 8. Tracking Layer (`tracking/`)

- **MLflow Tracker** (`mlflow_tracker.py`): Sets tracking URI, creates experiment, logs params/metrics/artifacts/models.

### 9. Persistence Layer (`persistence/`)

- **Metadata** (`metadata.py`): `ModelMetadata` dataclass with model name, task type, metrics, feature info, config snapshot, timestamp.
- **Model Store** (`model_store.py`): Saves/loads full pipeline (joblib) + metadata (JSON).

### 10. Serving Layer (`serving/`)

- **Schemas** (`schemas.py`): Pydantic models for API requests/responses.
- **Inference** (`inference.py`): `InferenceService` loads models from ModelStore and makes predictions.
- **App** (`app.py`): FastAPI app with `/health`, `/models`, `/predict` endpoints.

### 11. CLI Layer (`cli.py`)

Click-based CLI with 9 commands. Each command loads config, creates the pipeline, and runs the appropriate stage.

### 12. Orchestration Layer (`pipeline.py`)

`MLForgePipeline` coordinates the full workflow:
1. Load data
2. Detect column types + task type
3. Validate data
4. Generate EDA report
5. Clean data
6. Engineer features (fit on train only)
7. Split into train/test
8. For each model: create → tune (HPO) → CV → train → evaluate → explain → persist → track
9. Compare models
10. Generate final run report

## Design Patterns

| Pattern | Usage |
|---------|-------|
| **Strategy** | Pluggable processing steps (encoders, scalers, selectors) |
| **Factory** | Model creation via `ModelFactory.create()` |
| **Registry** | Model registry mapping names → wrapper classes |
| **Dependency Injection** | Config passed to all components |
| **Pipeline** | Data flows through sequential stages |
| **Template Method** | `ModelWrapper` ABC defines interface, subclasses implement |

## Data Flow

```
Raw Data
  → Loader (CSV/Parquet/JSON)
  → Detector (column types, task type)
  → Validator (schema, duplicates, leakage)
  → EDA (distributions, correlations)
  → Cleaner (missing values, outliers)
  → Splitter (train/test, stratified)
  → FeatureEngineer (encode, scale, select — fit on train only)
  → ModelFactory (create models)
  → OptunaTuner (HPO per model)
  → Evaluator (metrics, plots)
  → SHAPExplainer (feature importance)
  → ModelStore (save pipeline + metadata)
  → MLflowTracker (log params, metrics, artifacts)
  → FastAPI (serve predictions)
```
