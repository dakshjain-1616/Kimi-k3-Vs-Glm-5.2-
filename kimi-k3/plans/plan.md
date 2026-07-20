# AutoML — Production-Ready ML Automation Framework

## Goal

Build a complete, production-ready ML Automation Framework from scratch — a modular, extensible, well-tested Python package that automates the entire ML workflow on structured/tabular data: data validation → EDA → feature engineering → model training → hyperparameter tuning → evaluation → explainability → persistence → inference → deployment.

## Research Summary

- **MLflow** is the industry standard for experiment tracking (params, metrics, artifacts, model registry). Using MLflow Tracking API + MLflow Model Registry.
- **Optuna** is the most mature Python hyperparameter optimization framework with define-by-run API, pruning, visualization, and integration with MLflow.
- **SHAP** (TreeExplainer, KernelExplainer, LinearExplainer) is the standard for model explainability. TreeExplainer works with tree-based models; KernelExplainer is model-agnostic.
- **FastAPI** with Pydantic v2 is the standard for production ML inference serving — async, auto-docs, validation.
- **scikit-learn BaseEstimator/TransformerMixin** provides the standard interface for pipeline-compatible transformers.
- **Docker + Docker Compose** is the standard deployment pattern for ML services.
- **Click** is the standard Python CLI framework (lightweight, well-documented, composable).

## Architecture

### Design Philosophy

1. **Stage-based pipeline**: Each stage in the ML workflow is a self-contained module with a standard interface (input schema → transform → output schema).
2. **Separation of concerns**: Configuration (YAML) is separate from implementation (Python). Data schemas (Pydantic) are separate from business logic.
3. **Plugin-compatible**: Models, transformers, and metrics are registered via a registry pattern — adding a new model type requires one registration call.
4. **Deterministic by default**: All random seeds are set and tracked. Reproducibility is a first-class concern.
5. **Fail early, fail clearly**: Validation happens at pipeline construction time, not during training.

### Core Abstractions

- `Dataset`: Wraps a DataFrame with metadata (target, feature types, column schema)
- `PipelineStage`: Abstract base — every stage (validation, EDA, feature engineering, training) extends this
- `ModelRegistry`: Dictionary of model classes + their config schemas + applicability (classification/regression/both)
- `ExperimentTracker`: Wraps MLflow — log params, metrics, artifacts, models
- `Config`: Pydantic model loaded from YAML — drives everything
- `PipelineContext`: Passed through the pipeline — holds dataset, config, results, experiment tracker

## Subtasks

1. **Create directory structure and scaffolding** — set up the full repository tree with `__init__.py`, `setup.py`, `pyproject.toml`, `.gitignore`, `.env.example`, `requirements.txt`, and all empty module directories. Write the `pyproject.toml` with proper metadata, dependencies, and entry points (CLI).

2. **Implement core abstractions and config system** — `src/automl/core/`:
   - `dataset.py`: `Dataset` class wrapping pd.DataFrame, auto-detecting column types, target column, feature types
   - `config.py`: `AutoMLConfig` Pydantic model with all config fields, loaded from YAML via `ConfigLoader`
   - `registry.py`: `ModelRegistry`, `TransformerRegistry`, `MetricRegistry` — singleton registries
   - `exceptions.py`: Custom exceptions (ConfigError, PipelineError, ValidationError, ModelError)
   - `pipeline.py`: `PipelineContext`, `PipelineStage` base class, `Pipeline` orchestrator
   - `tracker.py`: `ExperimentTracker` wrapping MLflow
   - `utils.py`: Seed setting, logging setup, timer decorator, parallel execution helpers

3. **Implement automatic dataset detection** — `src/automl/detection/`:
   - `detector.py`: Auto-detect classification vs regression, column types (numerical, categorical, boolean, datetime, text, id), missing values, target column (heuristic: last column or named 'target'/'label'), feature cardinality, class imbalance

4. **Implement data validation** — `src/automl/validation/`:
   - `validator.py`: Data quality checks (missing % per column, constant columns, duplicate rows, data type mismatches, infinite values, extreme outliers, cardinality warnings)
   - `report.py`: Generate validation report as structured dict

5. **Implement EDA module** — `src/automl/eda/`:
   - `eda.py`: Auto-generate: correlation matrix, distribution plots, target distribution, pairwise feature interactions, missing value heatmap, summary statistics
   - `report.py`: Generate EDA report with markdown + saved plots

6. **Implement feature engineering pipeline** — `src/automl/features/`:
   - `transformer.py`: Custom sklearn-compatible transformers:
     - `MissingValueHandler`: strategy (mean, median, mode, constant, knn)
     - `OutlierHandler`: IQR, z-score, quantile capping
     - `CategoricalEncoder`: one-hot, label, target, frequency encoding
     - `NumericalScaler`: standard, minmax, robust, quantile
     - `DateTimeFeatureExtractor`: extract year, month, day, weekday, hour, etc.
     - `TextFeatureExtractor`: length, word count, char count
     - `FeatureSelector`: variance threshold, correlation filter, mutual info
     - `ColumnDropper`: drop id columns, constant columns, high-cardinality
   - `pipeline.py`: Build sklearn Pipeline/ColumnTransformer from config
   - `engineer.py`: `FeatureEngineer` — orchestrates the full feature engineering pipeline

7. **Implement model selection and training** — `src/automl/models/`:
   - `base.py`: `BaseModelWrapper` — common interface for all models (train, predict, predict_proba, get_params, get_feature_importance)
   - `classifiers.py`: Wrappers for LogisticRegression, RandomForestClassifier, XGBClassifier, LGBMClassifier, CatBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, SVC (with probability)
   - `regressors.py`: Wrappers for LinearRegression, RandomForestRegressor, XGBRegressor, LGBMRegressor, CatBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, SVR
   - `trainer.py`: `ModelTrainer` — trains all applicable models with default params, returns results dict
   - `selector.py`: `ModelSelector` — intelligently selects models based on dataset size, feature count, task type

8. **Implement hyperparameter optimization** — `src/automl/tuning/`:
   - `optimizer.py`: `HyperparameterOptimizer` using Optuna:
     - Defines search spaces for each model type
     - Supports configurable n_trials, timeout, pruner (MedianPruner)
     - Integrates with MLflow for trial tracking
     - Supports random search, Bayesian (TPE), and grid search strategies
   - `search_spaces.py`: Defines search space configurations for each model
   - `pruner.py`: Custom pruning strategies for early stopping

9. **Implement cross-validation** — `src/automl/cross_validation/`:
   - `cv.py`: `CrossValidator` — supports KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit
   - Returns per-fold metrics + aggregated metrics + fold models

10. **Implement model comparison** — `src/automl/comparison/`:
    - `comparator.py`: `ModelComparator` — ranks models by primary metric, generates comparison table, produces leaderboard, runs statistical tests (Wilcoxon signed-rank for pairwise comparison)

11. **Implement model evaluation** — `src/automl/evaluation/`:
    - `metrics.py`: Comprehensive metric computation (classification + regression)
    - `visualizer.py`: Auto-generate: confusion matrix, ROC curve, PR curve, residual plots, prediction vs actual, learning curves
    - `report.py`: Generate evaluation report with all metrics + plots

12. **Implement explainability** — `src/automl/explainability/`:
    - `explainer.py`: `ModelExplainer` — wraps SHAP:
      - TreeExplainer for tree-based models
      - KernelExplainer for others (with KMeans background summarization)
      - Generates: summary plot, bar plot, dependence plot, waterfall plot
    - `importance.py`: Permutation importance, built-in feature importance
    - `report.py`: Generate explainability report

13. **Implement model persistence** — `src/automl/persistence/`:
    - `persister.py`: `ModelPersister` — save/load models via MLflow Model Registry + joblib fallback
    - `metadata.py`: Save training metadata (config, feature names, column mapping, metrics, timestamp)

14. **Implement inference engine** — `src/automl/inference/`:
    - `engine.py`: `InferenceEngine` — load model + metadata, transform raw data, predict, return results with explanations
    - `batch.py`: Batch inference support with progress bar

15. **Implement CLI** — `src/automl/cli/`:
    - `main.py`: Click-based CLI with commands: train, evaluate, predict, compare, explain, benchmark, serve, clean, validate
    - `commands/`: Individual command implementations

16. **Implement FastAPI server** — `src/automl/api/`:
    - `server.py`: FastAPI app with endpoints: `/predict`, `/predict_batch`, `/explain`, `/health`, `/model_info`, `/metrics`
    - `schemas.py`: Pydantic request/response schemas
    - `dependencies.py`: Model loading, caching, lifecycle management

17. **Write configuration examples** — `configs/`:
    - `config.yaml`: Full configuration with all options
    - `config_titanic.yaml`: Titanic-specific config
    - `config_house_prices.yaml`: House Prices-specific config

18. **Write Docker and deployment files** — `docker/`:
    - `Dockerfile`: Multi-stage build for inference server
    - `docker-compose.yaml`: API server + MLflow tracking server + PostgreSQL
    - `entrypoint.sh`: Container startup script

19. **Write tests** — `tests/`:
    - `test_core/`: Tests for core abstractions
    - `test_detection/`: Tests for dataset detection
    - `test_validation/`: Tests for validation
    - `test_features/`: Tests for feature engineering
    - `test_models/`: Tests for model training
    - `test_tuning/`: Tests for hyperparameter optimization
    - `test_evaluation/`: Tests for evaluation
    - `test_explainability/`: Tests for explainability
    - `test_pipeline/`: End-to-end pipeline tests
    - `test_api/`: API endpoint tests
    - `conftest.py`: Shared fixtures (Titanic dataset, config)

20. **Write documentation** — `docs/`:
    - `index.md`: Documentation home
    - `installation.md`: Installation guide
    - `quickstart.md`: Quick start guide
    - `architecture.md`: Architecture overview (with Mermaid diagram)
    - `configuration.md`: Configuration reference
    - `api_reference.md`: Python API reference
    - `deployment.md`: Deployment guide
    - `examples/`: Example workflows

21. **Write example scripts** — `examples/`:
    - `titanic_workflow.py`: End-to-end Titanic example
    - `house_prices_workflow.py`: House Prices regression example
    - `custom_dataset.py`: Using the framework with a custom dataset

22. **Write README.md and final documentation** — project root README, CONTRIBUTING.md, LICENSE

## Deliverables

| File Path | Description |
|-----------|-------------|
| `/home/azureuser/AutoML/pyproject.toml` | Project metadata, dependencies, CLI entry points |
| `/home/azureuser/AutoML/setup.py` | Legacy setup file |
| `/home/azureuser/AutoML/requirements.txt` | All dependencies |
| `/home/azureuser/AutoML/.gitignore` | Git ignore rules |
| `/home/azureuser/AutoML/.env.example` | Environment variable template |
| `/home/azureuser/AutoML/README.md` | Project README |
| `/home/azureuser/AutoML/CONTRIBUTING.md` | Contribution guide |
| `/home/azureuser/AutoML/LICENSE` | MIT License |
| `/home/azureuser/AutoML/src/automl/__init__.py` | Package init |
| `/home/azureuser/AutoML/src/automl/core/*.py` | Core abstractions (config, dataset, registry, pipeline, tracker, utils) |
| `/home/azureuser/AutoML/src/automl/detection/*.py` | Automatic dataset detection |
| `/home/azureuser/AutoML/src/automl/validation/*.py` | Data validation |
| `/home/azureuser/AutoML/src/automl/eda/*.py` | Exploratory data analysis |
| `/home/azureuser/AutoML/src/automl/features/*.py` | Feature engineering pipeline |
| `/home/azureuser/AutoML/src/automl/models/*.py` | Model wrappers, training, selection |
| `/home/azureuser/AutoML/src/automl/tuning/*.py` | Hyperparameter optimization |
| `/home/azureuser/AutoML/src/automl/cross_validation/*.py` | Cross-validation |
| `/home/azureuser/AutoML/src/automl/comparison/*.py` | Model comparison |
| `/home/azureuser/AutoML/src/automl/evaluation/*.py` | Evaluation metrics and visualizations |
| `/home/azureuser/AutoML/src/automl/explainability/*.py` | SHAP and feature importance |
| `/home/azureuser/AutoML/src/automl/persistence/*.py` | Model persistence |
| `/home/azureuser/AutoML/src/automl/inference/*.py` | Inference engine |
| `/home/azureuser/AutoML/src/automl/cli/*.py` | CLI commands |
| `/home/azureuser/AutoML/src/automl/api/*.py` | FastAPI inference server |
| `/home/azureuser/AutoML/configs/*.yaml` | Configuration examples |
| `/home/azureuser/AutoML/tests/*.py` | Test suite |
| `/home/azureuser/AutoML/docs/*.md` | Documentation |
| `/home/azureuser/AutoML/examples/*.py` | Example workflows |
| `/home/azureuser/AutoML/docker/*` | Docker and deployment files |
| `/home/azureuser/AutoML/scripts/*.py` | Utility scripts |
| `/home/azureuser/AutoML/notebooks/*.ipynb` | Jupyter notebooks |
| `/home/azureuser/AutoML/reports/*.md` | Generated reports |

## Evaluation Criteria

- All 22 subtasks completed with working, tested code
- `pip install -e .` installs the package successfully
- `automl train --config configs/config_titanic.yaml` runs end-to-end on Titanic data
- `automl evaluate` generates evaluation report with metrics and plots
- `automl explain` generates SHAP explanations
- `automl predict` returns predictions from saved model
- `automl compare` produces model leaderboard
- `automl serve` starts FastAPI server with working `/predict` endpoint
- Test suite passes: `pytest tests/ -v`
- All models (LogisticRegression, RandomForest, XGBoost, LightGBM, CatBoost, ExtraTrees, GradientBoosting, SVM) train without errors
- No hardcoded dataset-specific logic — framework works with any structured dataset

## Technology Stack

| Component | Technology | Justification |
|-----------|-----------|---------------|
| Language | Python 3.11+ | Industry standard for ML |
| Data Processing | pandas, numpy | Universal, well-understood |
| ML Framework | scikit-learn | Standard API, pipeline compatibility |
| Gradient Boosting | XGBoost, LightGBM, CatBoost | Best-in-class, cover all use cases |
| Hyperparameter Tuning | Optuna | Best-in-class, define-by-run, pruning, visualizations |
| Experiment Tracking | MLflow | Industry standard, model registry, UI |
| Explainability | SHAP | Gold standard for model interpretability |
| Inference Server | FastAPI + Uvicorn | Async, auto-docs, Pydantic validation |
| Configuration | PyYAML + Pydantic v2 | Type-safe, validated config |
| CLI | Click | Standard, well-documented, composable |
| Testing | pytest + pytest-cov | Standard Python testing |
| Containerization | Docker + Docker Compose | Production deployment standard |
| Visualization | matplotlib, seaborn, plotly | Standard plotting libraries |
| Package Management | pip + setuptools | Universal Python packaging |

## Notes

- No GPU required — all models are CPU-trainable (typical for tabular data)
- CatBoost requires special handling (native categorical feature support)
- MLflow tracking URI defaults to `./mlruns` local directory
- SHAP TreeExplainer is used for tree-based models; KernelExplainer (with KMeans background) for others
- All random seeds are set via `utils.set_seed()` for reproducibility
- The framework does NOT auto-download datasets — users provide data paths