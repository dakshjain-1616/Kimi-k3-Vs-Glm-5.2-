"""Configuration system for mlforge — YAML loader → typed dataclasses.

All configuration is YAML-driven so no source code changes are needed to switch
datasets, models, or metrics. The :class:`MLForgeConfig` aggregator holds every
sub-config and can be loaded from disk via :func:`load_config`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Dataset loading, detection, validation, cleaning, and splitting."""

    path: Optional[str] = None
    format: str = "auto"  # auto | csv | parquet | json
    target: Optional[str] = None  # target column name; auto-detect if None
    task: str = "auto"  # auto | classification | regression
    test_size: float = 0.2
    val_size: float = 0.0  # 0 => no validation split (train/test only)
    random_state: int = 42
    stratify: Optional[bool] = None  # auto-decide if None

    # Cleaning
    missing_strategy: str = "auto"  # auto | mean | median | mode | knn | flag | drop
    outlier_strategy: str = "iqr"  # iqr | isolation_forest | none
    remove_duplicates: bool = True

    # Validation
    max_missing_ratio: float = 0.95
    min_unique_ratio: float = 0.0


@dataclass
class FeatureConfig:
    """Feature engineering: encoding, scaling, selection, imbalance."""

    # Encoding
    encoding: str = "auto"  # auto | onehot | ordinal | target | frequency
    max_onehot_cardinality: int = 10
    ordinal_threshold: int = 30

    # Scaling
    scaling: str = "auto"  # auto | standard | minmax | robust | none

    # Selection
    feature_selection: str = "auto"  # auto | kbest | variance | correlation | model | none
    n_features_to_select: Optional[int] = None
    variance_threshold: float = 0.01
    correlation_threshold: float = 0.95

    # Imbalance
    imbalance_strategy: str = "auto"  # auto | smote | undersample | class_weight | none
    sampling_strategy: Optional[str] = None


@dataclass
class ModelConfig:
    """Model selection and training."""

    models: List[str] = field(default_factory=lambda: ["random_forest"])
    task: str = "auto"  # auto | classification | regression
    random_state: int = 42
    n_jobs: int = -1


@dataclass
class TuningConfig:
    """Hyperparameter optimization with Optuna."""

    enabled: bool = True
    n_trials: int = 10
    timeout: Optional[int] = None  # seconds; None => no timeout
    sampler: str = "tpe"  # tpe | random | cmaes
    cv_folds: int = 5
    scoring: Optional[str] = None  # auto-select if None
    direction: str = "auto"  # auto | maximize | minimize


@dataclass
class EvaluationConfig:
    """Evaluation metrics and visualizations."""

    cv_folds: int = 5
    scoring: Optional[str] = None
    plots: bool = True
    report_dir: str = "reports"


@dataclass
class TrackingConfig:
    """MLflow experiment tracking."""

    enabled: bool = True
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "mlforge"
    run_name: Optional[str] = None
    log_models: bool = True


@dataclass
class ExplainabilityConfig:
    """SHAP and feature importance."""

    enabled: bool = True
    shap: bool = True
    permutation: bool = True
    max_display: int = 20
    n_samples: int = 100  # samples for KernelExplainer background


@dataclass
class PersistenceConfig:
    """Model persistence."""

    enabled: bool = True
    model_dir: str = "models"
    save_pipeline: bool = True


@dataclass
class PipelineConfig:
    """Which pipeline stages to run."""

    validate: bool = True
    eda: bool = True
    clean: bool = True
    engineer: bool = True
    split: bool = True
    tune: bool = True
    evaluate: bool = True
    explain: bool = True
    persist: bool = True
    track: bool = True


@dataclass
class MLForgeConfig:
    """Top-level aggregator config for the entire mlforge run."""

    seed: int = 42
    log_level: str = "INFO"
    log_file: Optional[str] = None
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: PathLike) -> Path:
        """Write this config back to YAML."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, default_flow_style=False, sort_keys=False)
        return p


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

# Mapping from config section name → dataclass type for recursive construction.
_SECTION_TYPES: Dict[str, type] = {
    "data": DataConfig,
    "features": FeatureConfig,
    "models": ModelConfig,
    "tuning": TuningConfig,
    "evaluation": EvaluationConfig,
    "tracking": TrackingConfig,
    "explainability": ExplainabilityConfig,
    "persistence": PersistenceConfig,
    "pipeline": PipelineConfig,
}

# Top-level scalar fields on MLForgeConfig.
_TOP_FIELDS = {"seed", "log_level", "log_file"}


def _build_subconfig(name: str, data: Dict[str, Any]) -> Any:
    """Build a sub-config dataclass from a dict, ignoring unknown keys."""
    cls = _SECTION_TYPES[name]
    known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
    return cls(**known)


def from_dict(data: Dict[str, Any]) -> MLForgeConfig:
    """Construct an :class:`MLForgeConfig` from a plain dict.

    Unknown keys are ignored so configs can be forward-compatible.
    """
    top = {k: v for k, v in data.items() if k in _TOP_FIELDS}
    kwargs: Dict[str, Any] = dict(top)
    for section, cls in _SECTION_TYPES.items():
        section_data = data.get(section, {})
        if isinstance(section_data, dict):
            kwargs[section] = _build_subconfig(section, section_data)
        else:
            kwargs[section] = section_data  # already a dataclass instance
    # Filter to only valid MLForgeConfig fields.
    valid = {k: v for k, v in kwargs.items() if k in MLForgeConfig.__dataclass_fields__}
    return MLForgeConfig(**valid)


def load_config(path: PathLike) -> MLForgeConfig:
    """Load a YAML config file into a typed :class:`MLForgeConfig`.

    Supports a simple inheritance mechanism: a top-level ``extends`` key points
    to a base config whose values are merged (current file overrides base).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    # Handle inheritance.
    base_path = raw.pop("extends", None)
    if base_path:
        base_full = (path.parent / base_path).resolve()
        if base_full.exists():
            with open(base_full, "r", encoding="utf-8") as bfh:
                base_raw = yaml.safe_load(bfh) or {}
            base_raw.pop("extends", None)
            # Deep merge: base first, then override with current.
            merged = _deep_merge(base_raw, raw)
            raw = merged

    return from_dict(raw)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into *base* (override wins)."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


__all__ = [
    "DataConfig",
    "FeatureConfig",
    "ModelConfig",
    "TuningConfig",
    "EvaluationConfig",
    "TrackingConfig",
    "ExplainabilityConfig",
    "PersistenceConfig",
    "PipelineConfig",
    "MLForgeConfig",
    "load_config",
    "from_dict",
]
