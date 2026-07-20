"""Automatic dataset detection.

Infers, with no manual configuration:
- task type (classification vs regression) from target dtype/cardinality
- per-column feature types (numeric / categorical / boolean / datetime)
- missing-value profile, high-cardinality / ID-like columns
- target column when not specified (common names, else last column)

The output is a FeatureMetadata pydantic model that is persisted alongside
the trained model so inference can validate incoming raw data.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from automl.core.constants import (
    HIGH_CARDINALITY_THRESHOLD,
    ID_UNIQUE_RATIO_THRESHOLD,
    TASK_CLASSIFICATION,
    TASK_REGRESSION,
    TYPE_BOOLEAN,
    TYPE_CATEGORICAL,
    TYPE_DATETIME,
    TYPE_NUMERIC,
)
from automl.core.exceptions import DetectionError

_COMMON_TARGET_NAMES = ["target", "label", "y", "class", "outcome", "survived",
                        "churn", "default", "income", "price"]


class FeatureMetadata(BaseModel):
    """Persisted schema describing the training dataset."""
    task: str
    target_column: str
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    boolean_columns: list[str] = Field(default_factory=list)
    datetime_columns: list[str] = Field(default_factory=list)
    id_columns: list[str] = Field(default_factory=list)
    dropped_columns: list[str] = Field(default_factory=list)
    n_rows: int = 0
    n_features: int = 0
    missing_fraction: dict[str, float] = Field(default_factory=dict)
    cardinality: dict[str, int] = Field(default_factory=dict)
    target_classes: Optional[list] = None
    class_balance: dict[str, float] = Field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return (self.numeric_columns + self.categorical_columns
                + self.boolean_columns + self.datetime_columns)


def detect_target_column(df: pd.DataFrame) -> str:
    """Heuristic: well-known names first, otherwise the last column."""
    lowered = {c.lower(): c for c in df.columns}
    for name in _COMMON_TARGET_NAMES:
        if name in lowered:
            return lowered[name]
    return df.columns[-1]


def detect_task(y: pd.Series) -> str:
    """Classification if non-numeric, boolean, or low-cardinality integer
    (<= 20 unique values); regression otherwise."""
    if y.dtype == bool or y.dtype == object or isinstance(y.dtype, pd.CategoricalDtype):
        return TASK_CLASSIFICATION
    nunique = y.nunique(dropna=True)
    if pd.api.types.is_integer_dtype(y) and nunique <= 20:
        return TASK_CLASSIFICATION
    if pd.api.types.is_float_dtype(y) and nunique <= 20 and (y.dropna() % 1 == 0).all():
        return TASK_CLASSIFICATION
    return TASK_REGRESSION


def _detect_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype != object:
        return False
    sample = series.dropna().head(100)
    if sample.empty:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return parsed.notna().mean() > 0.9
    except Exception:
        return False


def detect_column_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return TYPE_BOOLEAN
    if pd.api.types.is_numeric_dtype(series):
        # 0/1 or True/False-like integer columns are boolean
        if set(series.dropna().unique()).issubset({0, 1}) and series.nunique() <= 2:
            return TYPE_BOOLEAN
        return TYPE_NUMERIC
    if _detect_datetime(series):
        return TYPE_DATETIME
    return TYPE_CATEGORICAL


def detect_dataset(df: pd.DataFrame, target_column: Optional[str] = None,
                   task: Optional[str] = None) -> FeatureMetadata:
    """Run full automatic detection on a raw dataframe."""
    if df.empty:
        raise DetectionError("Dataset is empty")

    target = target_column or detect_target_column(df)
    if target not in df.columns:
        raise DetectionError(f"Target column '{target}' not in dataset columns")

    y = df[target]
    detected_task = task or detect_task(y)
    if detected_task not in (TASK_CLASSIFICATION, TASK_REGRESSION):
        raise DetectionError(f"Unknown task '{detected_task}'")

    meta = FeatureMetadata(task=detected_task, target_column=target, n_rows=len(df))
    n = max(len(df), 1)

    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        meta.missing_fraction[col] = float(s.isna().mean())
        meta.cardinality[col] = int(s.nunique(dropna=True))

        # ID-like: extremely high uniqueness ratio (and not numeric-continuous
        # for regression-style float columns). Datetime-parseable strings are
        # genuine features, not IDs, so exclude them from this heuristic.
        if (s.nunique(dropna=True) / n >= ID_UNIQUE_RATIO_THRESHOLD
                and (s.dtype == object or pd.api.types.is_integer_dtype(s))
                and not (s.dtype == object and _detect_datetime(s))):
            meta.id_columns.append(col)
            continue

        ctype = detect_column_type(s)
        if ctype == TYPE_NUMERIC:
            meta.numeric_columns.append(col)
        elif ctype == TYPE_CATEGORICAL:
            # high-cardinality strings behave like IDs
            if meta.cardinality[col] > HIGH_CARDINALITY_THRESHOLD:
                meta.id_columns.append(col)
            else:
                meta.categorical_columns.append(col)
        elif ctype == TYPE_BOOLEAN:
            meta.boolean_columns.append(col)
        else:
            meta.datetime_columns.append(col)

    meta.n_features = len(meta.feature_columns)

    if detected_task == TASK_CLASSIFICATION:
        classes = sorted(y.dropna().unique().tolist(), key=str)
        meta.target_classes = [str(c) for c in classes]
        counts = y.value_counts(normalize=True)
        meta.class_balance = {str(k): float(v) for k, v in counts.items()}

    return meta
