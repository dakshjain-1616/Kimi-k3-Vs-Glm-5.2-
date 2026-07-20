# MLForge — Production-Ready ML Automation Framework

## Goal
Build a complete, modular, production-ready ML automation framework (`mlforge`) that takes any structured/tabular dataset and automatically performs the full ML workflow: data validation → EDA → feature detection → cleaning → feature engineering → split → model selection → HPO → CV → comparison → evaluation → explainability → persistence → inference → deployment. Prioritize maintainability, extensibility, modularity, reproducibility, and developer experience.

## Research Summary
- **MLflow**: `mlflow.autolog()`, `mlflow.start_run()`, `mlflow.log_params/metrics/artifacts`, `mlflow.sklearn.log_model()`. Tracking URI configurable via env var `MLFLOW_TRACKING_URI`. Verified via mlflow.org docs.
- **SHAP**: `shap.TreeExplainer(model)` for tree-based models (XGBoost, LightGBM, CatBoost, RF, ExtraTrees). `explainer.shap_values(X)` returns values. `shap.summary_plot()` for visualization. For non-tree models (LogisticRegression, SVM), use `shap.LinearExplainer` or `shap.KernelExplainer` (slower) with fallback to permutation importance. Verified via shap.readthedocs.io.
- **Optuna**: `optuna.create_study(direction='maximize')`, `study.optimize(objective, n_trials=N)`. Also `optuna.integration.OptunaSearchCV` as drop-in for GridSearchCV. Verified via optuna.org docs.
- **CatBoost**: `pip install catboost` (v1.2.10), CPU-only works out of box. `CatBoostClassifier`/`CatBoostRegressor` with `verbose=0`, `allow_writing_files=False` to avoid artifact clutter. Verified via catboost.ai docs.
- **scikit-learn**: `ColumnTransformer` + `Pipeline` for leak-proof preprocessing (fit on train only). `StratifiedKFold` for CV. `cross_val_score` / `cross_validate` for CV metrics.
- **FastAPI**: Pydantic models for request/response schemas, `@app.post("/predict")` endpoint, uvicorn server.
- **imbalanced-learn**: `SMOTE`, `RandomUnderSampler`, `class_weight='balanced'` alternative.

## Approach
Build a Python package `mlforge` with a clean layered architecture:
- **Config layer**: YAML → typed dataclasses. No hardcoded values in source.
- **Data layer**: Detection, validation, cleaning, EDA, splitting — each a modular class.
- **Feature layer**: Encoding, scaling, selection, imbalance — composed into an sklearn `Pipeline`+`ColumnTransformer` for leakage prevention.
- **Model layer**: Uniform `ModelWrapper` abstraction over sklearn/xgb/lgbm/catboost. Factory + registry pattern. Task-type-aware model selection.
- **Tuning layer**: Optuna-based HPO with configurable budgets and search spaces per model.
- **Evaluation layer**: Comprehensive metrics + auto-visualizations for both classification and regression.
- **Explainability layer**: SHAP (tree/linear/kernel) + permutation importance with automatic fallback.
- **Tracking layer**: MLflow tracker abstraction — logs params, metrics, artifacts, models.
- **Persistence layer**: Joblib serialization of full pipeline (preprocessor + model) + JSON metadata.
- **Serving layer**: FastAPI app with Pydantic schemas, loads persisted pipeline.
- **CLI layer**: Click-based with subcommands: train, evaluate, predict, compare, explain, benchmark, serve, clean, validate.

**Key design principles**: Strategy pattern (pluggable processing steps), Factory pattern (model creation), Registry pattern (model/feature registries), Dependency injection (config passed to components), Pipeline pattern (data flows through stages). Deterministic via global seeding.

## Subtasks

### Phase 1: Project Scaffolding & Core
1. **Project structure + packaging** — Create full directory tree (src/mlforge/, configs/, datasets/, experiments/, models/, notebooks/, tests/, docs/, scripts/, reports/, logs/, docker/, ci/, examples/). Write `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.env.example`, `Makefile`. (verify: `pip install -e .` succeeds, `python -c "import mlforge"` works)
2. **Core utilities + config system** — `src/mlforge/utils.py` (logging setup, `set_seed()`, IO helpers, timing decorator). `src/mlforge/config.py` (YAML loader → typed dataclasses: `DataConfig`, `FeatureConfig`, `ModelConfig`, `TuningConfig`, `EvaluationConfig`, `TrackingConfig`, `MLForgeConfig` aggregator). Write `configs/default.yaml`, `configs/classification.yaml`, `configs/regression.yaml`. (verify: load a YAML config and access typed fields)

### Phase 2: Data Layer
3. **Data loader + detector** — `data/loader.py` (load CSV/parquet/json, auto-infer dtypes). `data/detector.py` (`ColumnDetector` — auto-detect numerical/categorical/boolean/datetime columns, missing value patterns, cardinality; `TaskDetector` — classify classification vs regression based on target cardinality + dtype + unique ratio). (verify: load Titanic CSV, detect column types + task type correctly)
4. **Data validator + EDA + cleaner** — `data/validator.py` (schema validation, duplicate detection, empty columns, constant columns, leakage-risk columns). `data/eda.py` (generate EDA report: distributions, correlations, missing-value heatmap, target distribution — save HTML/markdown + PNG plots to reports/). `data/cleaner.py` (missing value handling: mean/median/mode/KNN/flag; outlier detection: IQR/isolation forest; duplicate removal). (verify: run EDA on Titanic, check report files generated)
5. **Data splitter** — `data/splitter.py` (train/val/test split with stratification for classification, configurable ratios, deterministic seeding). (verify: split Titanic, check stratified class proportions preserved)

### Phase 3: Feature Layer
6. **Feature engineering pipeline** — `features/encoding.py` (OneHot, Ordinal, Target, Frequency encoders — auto-select based on cardinality). `features/scaling.py` (Standard, MinMax, Robust, None — auto-select). `features/selection.py` (SelectKBest, variance threshold, correlation filter, model-based selection). `features/imbalance.py` (SMOTE, RandomUnderSampler, class_weight). `features/engine.py` (`FeatureEngineer` — composes all into sklearn `Pipeline`+`ColumnTransformer`, fit on train only to prevent leakage). (verify: build feature pipeline on Titanic, check transformed shape, confirm no NaN in output)

### Phase 4: Model Layer
7. **Model abstractions + registry + factory** — `models/base.py` (`ModelWrapper` ABC: `fit`, `predict`, `predict_proba`, `get_params`, `set_params`, `feature_importances_`). `models/registry.py` (model registry mapping model names → wrapper classes, tagged with supported task types). `models/classifiers.py` (LogisticRegression, RandomForest, XGBoost, LightGBM, CatBoost, ExtraTrees, GradientBoosting, SVM wrappers). `models/regressors.py` (same models for regression). `models/factory.py` (`ModelFactory.create(name, task_type, params)`). (verify: instantiate each model, check `fit`+`predict` on small synthetic data)

### Phase 5: Tuning Layer
8. **HPO with Optuna** — `tuning/search_space.py` (per-model hyperparameter search spaces as functions returning optuna trial suggestions). `tuning/optuna_tuner.py` (`OptunaTuner` — creates study, defines objective using cross_val_score, optimizes, returns best params; configurable n_trials, timeout, sampler). (verify: tune RandomForest on small data, check best params returned)

### Phase 6: Evaluation Layer
9. **Evaluation metrics + visualizer** — `evaluation/metrics.py` (classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC; regression: MAE, RMSE, R², MAPE). `evaluation/classifier_eval.py` + `regressor_eval.py` (full evaluation reports). `evaluation/visualizer.py` (confusion matrix, ROC curve, PR curve, residual plots, prediction-vs-actual — save PNGs to reports/). (verify: evaluate a trained model, check metric dict + plot files)

### Phase 7: Explainability Layer
10. **SHAP + importance** — `explainability/shap_explainer.py` (auto-select TreeExplainer/LinearExplainer/KernelExplainer based on model type, compute SHAP values, generate summary/beeswarm/waterfall plots). `explainability/importance.py` (feature_importances_ extraction, permutation importance with sklearn). (verify: explain a tree model, check SHAP plot generated)

### Phase 8: Tracking + Persistence
11. **MLflow tracking** — `tracking/mlflow_tracker.py` (`MLflowTracker` — set tracking URI, create experiment, start run, log params/metrics/artifacts/models, log feature metadata). `tracking/experiment.py` (experiment management: list experiments, compare runs). (verify: log a dummy run, check mlruns/ directory created)
12. **Model persistence + registry** — `persistence/metadata.py` (`ModelMetadata` dataclass: model name, task type, metrics, feature info, training stats, config snapshot, timestamp, version). `persistence/model_store.py` (`ModelStore.save(pipeline, metadata)` → joblib + JSON; `ModelStore.load(model_id)` → pipeline + metadata; list saved models). (verify: save + load a model, check metadata JSON)

### Phase 9: Orchestration
13. **Pipeline orchestrator** — `pipeline.py` (`MLForgePipeline` — orchestrates full workflow: load → detect → validate → EDA → clean → engineer features → split → select models → tune → CV → compare → evaluate → explain → persist → track. Each stage calls the appropriate module. Configurable which stages to run. Generates a final run report). (verify: run full pipeline on Titanic with 2 models + 5 HPO trials, check all artifacts generated)

### Phase 10: CLI + Serving
14. **CLI** — `cli.py` (Click-based: `train`, `evaluate`, `predict`, `compare`, `explain`, `benchmark`, `serve`, `clean`, `validate` commands. Each takes `--config` path). Write `configs/examples/titanic.yaml`, `configs/examples/adult_income.yaml`, `configs/examples/house_prices.yaml`. (verify: `mlforge train --config configs/examples/titanic.yaml` runs)
15. **FastAPI serving** — `serving/schemas.py` (Pydantic request/response models). `serving/inference.py` (load model from store, preprocess input, predict). `serving/app.py` (FastAPI app with `/health`, `/predict`, `/models` endpoints). (verify: start server, curl /health returns 200, curl /predict returns prediction)

### Phase 11: Docker + CI + Tests
16. **Docker + CI** — `docker/Dockerfile` (multi-stage: build + runtime). `docker/docker-compose.yml` (API + MLflow tracking server services). `ci/github-actions.yml` (lint, test, build on push/PR). (verify: Dockerfile syntax valid, docker-compose config valid)
17. **Tests** — `tests/unit/` (test detector, cleaner, config loader, model factory, metrics). `tests/integration/` (test feature pipeline, tuning, persistence). `tests/pipeline/` (test full pipeline on synthetic data). `tests/conftest.py` (fixtures: synthetic classification + regression datasets). (verify: `pytest tests/ -v` passes)

### Phase 12: Documentation + Examples
18. **Documentation** — `docs/README.md` (overview), `docs/installation.md`, `docs/quick_start.md`, `docs/architecture.md` (layered architecture diagram + explanation), `docs/api.md` (module reference). Root `README.md` (comprehensive: features, install, quick start, architecture summary, config reference, CLI reference, examples, contributing). (verify: all docs exist with substantive content)
19. **Example workflows + end-to-end verification** — `examples/train_titanic.py`, `examples/evaluate_model.py`, `examples/serve_model.py`. `scripts/download_datasets.py` (download Titanic, Adult Income, House Prices from public URLs/seaborn). `notebooks/quickstart.ipynb` (or .py version). Run full end-to-end: download Titanic → train → evaluate → explain → serve → predict. (verify: complete workflow runs without errors, all artifacts generated, predictions returned)

## Deliverables
| File Path | Description |
|-----------|-------------|
| /home/azureuser/AutoML2/pyproject.toml | Package metadata + dependencies |
| /home/azureuser/AutoML2/src/mlforge/ | Core framework package (all modules) |
| /home/azureuser/AutoML2/configs/ | YAML config files (default, classification, regression, examples) |
| /home/azureuser/AutoML2/tests/ | Unit, integration, pipeline tests |
| /home/azureuser/AutoML2/docker/ | Dockerfile + docker-compose |
| /home/azureuser/AutoML2/ci/ | CI config |
| /home/azureuser/AutoML2/docs/ | Documentation |
| /home/azureuser/AutoML2/examples/ | Example scripts |
| /home/azureuser/AutoML2/scripts/ | Utility scripts |
| /home/azureuser/AutoML2/README.md | Comprehensive project README |

## Evaluation Criteria
- `pip install -e .` succeeds and `import mlforge` works
- CLI command `mlforge train --config configs/examples/titanic.yaml` runs end-to-end and produces: trained model, evaluation metrics, SHAP plots, MLflow run, saved model artifact
- `pytest tests/` passes (unit + integration + pipeline tests)
- FastAPI server starts and `/predict` returns a valid prediction
- Config is fully YAML-driven — no source code changes needed to switch datasets/models/metrics
- All 8 model types can be instantiated and trained
- Framework auto-detects classification vs regression correctly

## Notes
- **Hardware**: 4 CPU cores, no GPU, 15.6GB RAM. Use CPU-only model training with small datasets (Titanic ~900 rows). Keep HPO trials low (5-10) for verification.
- **Datasets**: Use seaborn's built-in datasets (titanic) or scikit-learn datasets for zero-download testing. For Adult Income / House Prices, provide download script but don't require them for verification.
- **Reproducibility**: Global seed setting (random, numpy, sklearn, xgboost, lightgbm, catboost, optuna).
- **No GPU needed**: All models run on CPU. CatBoost/LightGBM/XGBoost CPU modes.
- **Package name**: `mlforge` — forge ML models with minimal config.
