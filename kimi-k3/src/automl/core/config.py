"""Configuration system: Pydantic v2 models loaded from YAML.

Design decision: configuration is fully separated from implementation.
Every behaviour knob (models, tuning budget, feature engineering toggles,
metrics, seeds) is expressed here and validated at load time — the pipeline
fails early with a clear error rather than mid-training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

from automl.core.constants import DEFAULT_RANDOM_SEED
from automl.core.exceptions import ConfigError


class DataConfig(BaseModel):
    path: str = Field(..., description="Path to a CSV dataset")
    target_column: Optional[str] = Field(
        None, description="Target column; auto-detected if omitted")
    task: Optional[Literal["classification", "regression"]] = Field(
        None, description="Task override; auto-detected if omitted")
    test_size: float = 0.15
    val_size: float = 0.15
    stratify: bool = True


class FeatureEngineeringConfig(BaseModel):
    handle_missing: bool = True
    numeric_impute_strategy: Literal["median", "mean", "constant"] = "median"
    categorical_impute_strategy: Literal["most_frequent", "constant"] = "most_frequent"
    clip_outliers: bool = True
    outlier_iqr_factor: float = 1.5
    scale_numeric: bool = True
    low_cardinality_threshold: int = Field(
        10, description="<= threshold -> one-hot, else ordinal encoding")
    extract_datetime_features: bool = True
    drop_id_columns: bool = True
    feature_selection: bool = False
    variance_threshold: float = 0.0
    handle_imbalance: bool = False
    imbalance_strategy: Literal["class_weight", "smote"] = "class_weight"
    drop_leakage_columns: bool = True


class TuningConfig(BaseModel):
    enabled: bool = True
    strategy: Literal["bayesian", "random"] = "bayesian"
    n_trials: int = 20
    timeout: Optional[int] = Field(None, description="Seconds budget; overrides n_trials if hit first")
    cv_folds: int = 5
    scoring: Optional[str] = Field(None, description="Primary metric; default roc_auc (clf) / r2 (reg)")


class TrainingConfig(BaseModel):
    models: list[str] = Field(
        default_factory=lambda: ["logistic_regression", "random_forest", "xgboost"],
        description="Models to train; 'all' expands to every applicable model")
    cv_folds: int = 5


class EvaluationConfig(BaseModel):
    metrics: list[str] = Field(default_factory=list,
                               description="Empty -> full default metric set for the task")
    generate_plots: bool = True


class ExplainabilityConfig(BaseModel):
    enabled: bool = True
    shap_sample_size: int = 500
    permutation_repeats: int = 10


class TrackingConfig(BaseModel):
    enabled: bool = True
    tracking_uri: str = "sqlite:///experiments/mlflow.db"
    experiment_name: str = "automl_default"


class OutputConfig(BaseModel):
    models_dir: str = "models"
    reports_dir: str = "reports"
    logs_dir: str = "logs"


class AutoMLConfig(BaseModel):
    """Root configuration object for the whole framework."""
    random_seed: int = DEFAULT_RANDOM_SEED
    data: DataConfig
    feature_engineering: FeatureEngineeringConfig = FeatureEngineeringConfig()
    tuning: TuningConfig = TuningConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    explainability: ExplainabilityConfig = ExplainabilityConfig()
    tracking: TrackingConfig = TrackingConfig()
    output: OutputConfig = OutputConfig()

    @field_validator("random_seed")
    @classmethod
    def _seed_range(cls, v: int) -> int:
        if v < 0:
            raise ValueError("random_seed must be >= 0")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AutoMLConfig":
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in {p}: {e}") from e
        if not isinstance(raw, dict):
            raise ConfigError(f"Config {p} must be a YAML mapping")
        try:
            return cls(**raw)
        except Exception as e:
            raise ConfigError(f"Invalid configuration in {p}: {e}") from e

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))
