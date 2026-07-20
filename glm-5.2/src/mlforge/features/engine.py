"""Feature engineer for mlforge — composes encoding, scaling, selection into a
leak-proof sklearn Pipeline + ColumnTransformer (fit on train only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from ..config import FeatureConfig
from ..data.detector import DetectionResult
from ..utils import get_logger
from .encoding import build_encoder, select_encoder
from .scaling import build_scaler, select_scaler
from .selection import build_selector

logger = get_logger("features.engine")


class BoolCaster(BaseEstimator, TransformerMixin):
    """Cast boolean columns to Int64 so downstream sklearn transformers accept them.

    This transformer is embedded *inside* the sklearn Pipeline so it is
    serialized with the pipeline and applied automatically on load/predict.
    """

    def __init__(self, boolean_cols=None):
        self.boolean_cols = boolean_cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            return X
        X = X.copy()
        for col in self.boolean_cols:
            if col in X.columns and X[col].dtype == bool:
                X[col] = X[col].astype("Int64")
        return X


@dataclass
class FeatureInfo:
    """Metadata about the engineered feature pipeline."""

    numerical_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    boolean_cols: List[str] = field(default_factory=list)
    encoders: Dict[str, str] = field(default_factory=dict)
    scaler: str = "none"
    selector: str = "none"
    n_features_in: int = 0
    n_features_out: int = 0
    feature_names: List[str] = field(default_factory=list)


class FeatureEngineer:
    """Build a leak-proof preprocessing pipeline.

    The pipeline is composed of:
    1. A :class:`ColumnTransformer` that applies per-column encoders + scalers.
    2. An optional feature-selection step.

    The transformer is **fit on the training set only** to prevent data leakage.
    """

    def __init__(self, config: Optional[FeatureConfig] = None, task: str = "classification"):
        self.config = config or FeatureConfig()
        self.task = task
        self.pipeline_: Optional[Pipeline] = None
        self.info_: FeatureInfo = FeatureInfo()

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None, detection: Optional[DetectionResult] = None) -> "FeatureEngineer":
        """Fit the feature pipeline on training data *X*."""
        numerical, categorical, boolean = self._resolve_columns(X, detection)
        self.info_.numerical_cols = numerical
        self.info_.categorical_cols = categorical
        self.info_.boolean_cols = boolean

        # Cast boolean columns to int so sklearn transformers accept them.
        X = X.copy()
        for col in boolean:
            if col in X.columns and X[col].dtype == bool:
                X[col] = X[col].astype("Int64")
        # Treat boolean columns as categorical for encoding purposes.
        cat_cols_all = categorical + boolean

        # Build per-column encoders for categorical features.
        cat_transformers = []
        encoders: Dict[str, str] = {}
        for col in categorical + boolean:
            n_unique = int(X[col].nunique(dropna=True)) if col in X.columns else 1
            enc_name = select_encoder(
                n_unique=n_unique,
                strategy=self.config.encoding,
                max_onehot_cardinality=self.config.max_onehot_cardinality,
                ordinal_threshold=self.config.ordinal_threshold,
            )
            encoders[col] = enc_name
            encoder = build_encoder(enc_name)
            # Wrap with a simple imputer for safety, then encode.
            if enc_name == "target":
                # TargetEncoder needs y.
                step = Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", encoder),
                ])
                cat_transformers.append((f"enc_{col}", step, [col]))
            else:
                step = Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", encoder),
                ])
                cat_transformers.append((f"enc_{col}", step, [col]))
        self.info_.encoders = encoders

        # Numeric pipeline: impute + scale.
        scaler_name = select_scaler(self.config.scaling, self.task)
        scaler = build_scaler(scaler_name)
        self.info_.scaler = scaler_name
        num_transformer = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", scaler),
        ])

        transformers = []
        if numerical:
            transformers.append(("num", num_transformer, numerical))
        transformers.extend(cat_transformers)

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,  # dense output for simplicity
        )

        # Feature selection step.
        selector_name = self.config.feature_selection
        selector = build_selector(
            strategy=selector_name,
            task=self.task,
            n_features=self.config.n_features_to_select,
            variance_threshold=self.config.variance_threshold,
            correlation_threshold=self.config.correlation_threshold,
        )
        self.info_.selector = selector_name if selector is not None else "none"

        steps = [("cast_bool", BoolCaster(boolean_cols=boolean)), ("preprocess", preprocessor)]
        if selector is not None:
            steps.append(("select", selector))

        self.pipeline_ = Pipeline(steps)
        self.pipeline_.fit(X, y)

        # Record output feature info.
        self.info_.n_features_in = X.shape[1]
        try:
            Xt = self.pipeline_.transform(X.head(min(50, len(X))))
            self.info_.n_features_out = Xt.shape[1]
        except Exception:
            self.info_.n_features_out = -1
        try:
            self.info_.feature_names = self.get_feature_names()
        except Exception:
            self.info_.feature_names = []

        logger.info(
            "FeatureEngineer fit: %d cols in (%d num, %d cat, %d bool) -> %d features out",
            X.shape[1], len(numerical), len(categorical), len(boolean), self.info_.n_features_out,
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform *X* using the fitted pipeline."""
        X = X.copy()
        for col in self.info_.boolean_cols:
            if col in X.columns and X[col].dtype == bool:
                X[col] = X[col].astype("Int64")
        return self.pipeline_.transform(X)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, detection: Optional[DetectionResult] = None) -> np.ndarray:
        self.fit(X, y, detection)
        return self.transform(X)

    def get_feature_names(self) -> List[str]:
        """Return output feature names after transformation (best-effort)."""
        if self.pipeline_ is None:
            return []
        try:
            pre = self.pipeline_.named_steps["preprocess"]
            names: List[str] = []
            for name, trans, cols in pre.transformers_:
                if trans == "drop":
                    continue
                if hasattr(trans, "get_feature_names_out"):
                    out = trans.get_feature_names_out()
                    names.extend([f"{name}__{n}" for n in out])
                else:
                    names.extend([f"{name}__{c}" for c in cols])
            # If a selector dropped features, trim the list.
            if "select" in self.pipeline_.named_steps:
                sel = self.pipeline_.named_steps["select"]
                if hasattr(sel, "get_support"):
                    mask = sel.get_support()
                    names = [n for n, m in zip(names, mask) if m]
            return names
        except Exception:
            return []

    # ------------------------------------------------------------------
    def _resolve_columns(self, X: pd.DataFrame, detection: Optional[DetectionResult]) -> Tuple[List[str], List[str], List[str]]:
        """Determine numerical / categorical / boolean columns."""
        if detection is not None:
            numerical = [c for c in detection.numerical if c in X.columns]
            categorical = [c for c in detection.categorical if c in X.columns]
            boolean = [c for c in detection.boolean if c in X.columns]
            return numerical, categorical, boolean
        # Fallback: infer from dtypes.
        numerical = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
        boolean = X.select_dtypes(include=["bool"]).columns.tolist()
        return numerical, categorical, boolean


__all__ = ["FeatureInfo", "FeatureEngineer"]
