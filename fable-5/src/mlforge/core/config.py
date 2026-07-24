"""Pydantic v2 configuration schemas and YAML loader for MLForge.

Every experiment is fully described by a single YAML file validated at load
time.  Changing dataset, target, models, HPO budget, metrics or feature
options requires zero code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

TaskType = Literal["auto", "classification", "regression"]

KNOWN_MODELS_CLASSIFICATION = {
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "svm",
    "xgboost",
    "lightgbm",
    "catboost",
}
KNOWN_MODELS_REGRESSION = {
    "linear_regression",
    "ridge",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "svm",
    "xgboost",
    "lightgbm",
    "catboost",
}
KNOWN_MODELS = KNOWN_MODELS_CLASSIFICATION | KNOWN_MODELS_REGRESSION


class DatasetConfig(BaseModel):
    """Where the data comes from and what the target is."""

    name: str = Field(..., description="Human-readable dataset name")
    source: str = Field(
        ...,
        description=(
            "Path to a CSV/parquet file, or a built-in fetcher: "
            "'builtin:titanic' | 'builtin:california_housing'"
        ),
    )
    target: Optional[str] = Field(
        None, description="Target column name. If omitted, profiler guesses (with warning)."
    )
    task_type: TaskType = Field("auto", description="Task type; 'auto' = infer from target.")
    drop_columns: list[str] = Field(default_factory=list, description="Columns to drop upfront.")
    datetime_columns: list[str] = Field(
        default_factory=list, description="Columns to parse as datetimes."
    )


class SplitConfig(BaseModel):
    """Train / validation / test split fractions."""

    test_size: float = Field(0.2, gt=0.0, lt=0.9)
    val_size: float = Field(0.1, ge=0.0, lt=0.9)
    stratify: bool = Field(True, description="Stratify splits for classification tasks.")

    @model_validator(mode="after")
    def _check_total(self) -> "SplitConfig":
        if self.test_size + self.val_size >= 0.9:
            raise ValueError("test_size + val_size must be < 0.9 so training data remains")
        return self


class FeatureConfig(BaseModel):
    """Feature-engineering / preprocessing options."""

    numeric_imputation: Literal["median", "mean", "constant"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "most_frequent"
    scaling: Literal["standard", "minmax", "robust", "none"] = "standard"
    outlier_clipping: bool = Field(True, description="IQR-based clipping of numeric outliers.")
    outlier_iqr_multiplier: float = Field(3.0, gt=0.0)
    max_onehot_cardinality: int = Field(
        12, ge=2, description="Categoricals with <= this many levels are one-hot encoded."
    )
    high_cardinality_encoding: Literal["frequency", "ordinal"] = "frequency"
    datetime_expansion: bool = Field(True, description="Expand datetime cols into parts.")
    feature_selection: bool = Field(False, description="Optional variance/model-based selection.")
    feature_selection_threshold: float = Field(0.0, ge=0.0)


class ImbalanceConfig(BaseModel):
    """Class-imbalance handling (classification only)."""

    class_weights: bool = Field(True, description="Use balanced class weights where supported.")
    smote: bool = Field(False, description="Apply SMOTE inside the training pipeline.")
    smote_k_neighbors: int = Field(5, ge=1)


class HPOConfig(BaseModel):
    """Optuna hyperparameter-optimization budget."""

    enabled: bool = True
    n_trials: int = Field(10, ge=1, description="Optuna trials per model.")
    timeout_seconds: Optional[int] = Field(None, ge=1, description="Per-model wall-clock cap.")
    cv_folds: int = Field(3, ge=2, le=10)
    scoring: Optional[str] = Field(
        None,
        description="sklearn scoring string; default roc_auc (binary), f1_weighted (multiclass), r2 (regression).",
    )


class ModelsConfig(BaseModel):
    """Which models to train."""

    include: list[str] = Field(
        default_factory=list,
        description="Model keys to train; empty = all registry models for the task.",
    )
    exclude: list[str] = Field(default_factory=list)

    @field_validator("include", "exclude")
    @classmethod
    def _check_known(cls, v: list[str]) -> list[str]:
        unknown = set(v) - KNOWN_MODELS
        if unknown:
            raise ValueError(
                f"Unknown model keys: {sorted(unknown)}. Known: {sorted(KNOWN_MODELS)}"
            )
        return v


class TrackingConfig(BaseModel):
    """MLflow tracking settings (local file mode)."""

    enabled: bool = True
    tracking_uri: str = Field("experiments/mlruns", description="Local mlruns directory.")
    experiment_name: str = "mlforge"


class OutputConfig(BaseModel):
    """Where artifacts land."""

    models_dir: str = "models"
    reports_dir: str = "reports"
    logs_dir: str = "logs"


class MLForgeConfig(BaseModel):
    """Top-level experiment configuration."""

    experiment_name: str = Field(..., min_length=1)
    seed: int = Field(42, ge=0)
    dataset: DatasetConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    imbalance: ImbalanceConfig = Field(default_factory=ImbalanceConfig)
    hpo: HPOConfig = Field(default_factory=HPOConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> MLForgeConfig:
    """Load and validate a YAML config file into a typed :class:`MLForgeConfig`.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        With a clear message if the YAML is malformed or fails validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:  # pragma: no cover - depends on malformed input
        raise ValueError(f"Malformed YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    try:
        return MLForgeConfig.model_validate(raw)
    except Exception as exc:
        raise ValueError(f"Invalid config {path}:\n{exc}") from exc
