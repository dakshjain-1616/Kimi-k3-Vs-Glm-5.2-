"""Data detection for mlforge — column type detection and task type detection.

ColumnDetector: auto-detect numerical/categorical/boolean/datetime columns,
missing-value patterns, and cardinality.

TaskDetector: classify classification vs regression based on target cardinality,
dtype, and unique-value ratio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..utils import get_logger

logger = get_logger("data.detector")


# ---------------------------------------------------------------------------
# Column detection
# ---------------------------------------------------------------------------


@dataclass
class ColumnInfo:
    """Metadata about a single column."""

    name: str
    dtype: str
    semantic_type: str  # numerical | categorical | boolean | datetime | text | constant | empty
    n_unique: int
    n_missing: int
    missing_ratio: float
    cardinality_ratio: float  # n_unique / n_rows
    is_target: bool = False
    sample_values: List[object] = field(default_factory=list)


@dataclass
class DetectionResult:
    """Result of running :class:`ColumnDetector` on a DataFrame."""

    columns: Dict[str, ColumnInfo]
    numerical: List[str]
    categorical: List[str]
    boolean: List[str]
    datetime: List[str]
    text: List[str]
    constant: List[str]
    empty: List[str]
    target: Optional[str]
    n_rows: int
    n_cols: int

    def summary(self) -> str:
        lines = [
            f"Detection result: {self.n_rows} rows x {self.n_cols} cols",
            f"  numerical:   {self.numerical}",
            f"  categorical: {self.categorical}",
            f"  boolean:     {self.boolean}",
            f"  datetime:    {self.datetime}",
            f"  text:        {self.text}",
            f"  constant:    {self.constant}",
            f"  empty:       {self.empty}",
            f"  target:      {self.target}",
        ]
        return "\n".join(lines)


class ColumnDetector:
    """Auto-detect column types in a DataFrame.

    Heuristics
    ----------
    - **datetime**: parsed by ``pandas.to_datetime`` successfully for >50% of
      non-null values, or dtype is ``datetime64``.
    - **boolean**: exactly 2 unique non-null values that look like 0/1,
      True/False, yes/no, etc.
    - **numerical**: numeric dtype (int/float) and not boolean.
    - **categorical**: object/string/integer with low cardinality ratio
      (default <= 0.05) and n_unique <= ``max_categorical_unique``.
    - **text**: object/string with high cardinality (treated like categorical
      but flagged for awareness).
    - **constant**: only 1 unique non-null value.
    - **empty**: all values missing.
    """

    def __init__(
        self,
        max_categorical_unique: int = 30,
        max_categorical_ratio: float = 0.05,
        datetime_sample: int = 100,
    ):
        self.max_categorical_unique = max_categorical_unique
        self.max_categorical_ratio = max_categorical_ratio
        self.datetime_sample = datetime_sample

    def detect(self, df: pd.DataFrame, target: Optional[str] = None) -> DetectionResult:
        """Detect column types for *df*.

        Parameters
        ----------
        df : DataFrame
        target : str, optional
            If given, mark this column as the target.
        """
        n_rows = len(df)
        columns: Dict[str, ColumnInfo] = {}
        numerical, categorical, boolean, datetime, text, constant, empty = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )

        for col in df.columns:
            series = df[col]
            info = self._detect_column(col, series, n_rows, is_target=(col == target))
            columns[col] = info

            bucket = info.semantic_type
            if bucket == "numerical":
                numerical.append(col)
            elif bucket == "categorical":
                categorical.append(col)
            elif bucket == "boolean":
                boolean.append(col)
            elif bucket == "datetime":
                datetime.append(col)
            elif bucket == "text":
                text.append(col)
            elif bucket == "constant":
                constant.append(col)
            elif bucket == "empty":
                empty.append(col)

        result = DetectionResult(
            columns=columns,
            numerical=numerical,
            categorical=categorical,
            boolean=boolean,
            datetime=datetime,
            text=text,
            constant=constant,
            empty=empty,
            target=target,
            n_rows=n_rows,
            n_cols=len(df.columns),
        )
        logger.info("Detected: %d numerical, %d categorical, %d boolean, %d datetime",
                     len(numerical), len(categorical), len(boolean), len(datetime))
        return result

    def _detect_column(
        self, name: str, series: pd.Series, n_rows: int, is_target: bool = False
    ) -> ColumnInfo:
        n_missing = int(series.isna().sum())
        missing_ratio = n_missing / n_rows if n_rows else 0.0
        non_null = series.dropna()
        n_unique = int(non_null.nunique())
        cardinality_ratio = n_unique / n_rows if n_rows else 0.0
        sample = non_null.head(5).tolist()

        # Empty column.
        if n_unique == 0:
            return ColumnInfo(name, str(series.dtype), "empty", 0, n_missing,
                              missing_ratio, 0.0, is_target, sample)

        # Constant column.
        if n_unique == 1:
            return ColumnInfo(name, str(series.dtype), "constant", n_unique, n_missing,
                              missing_ratio, cardinality_ratio, is_target, sample)

        semantic = self._classify(name, series, non_null, n_unique, cardinality_ratio)
        return ColumnInfo(
            name=name,
            dtype=str(series.dtype),
            semantic_type=semantic,
            n_unique=n_unique,
            n_missing=n_missing,
            missing_ratio=missing_ratio,
            cardinality_ratio=cardinality_ratio,
            is_target=is_target,
            sample_values=sample,
        )

    def _classify(
        self, name: str, series: pd.Series, non_null: pd.Series,
        n_unique: int, cardinality_ratio: float,
    ) -> str:
        # Datetime detection.
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        if series.dtype == object:
            sample = non_null.head(self.datetime_sample)
            if len(sample) > 0:
                try:
                    import warnings

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        parsed = pd.to_datetime(sample, errors="coerce")
                    if parsed.notna().sum() / len(sample) > 0.5:
                        return "datetime"
                except Exception:
                    pass

        # Boolean detection.
        if self._is_boolean(non_null, n_unique):
            return "boolean"

        # Numerical detection.
        if pd.api.types.is_numeric_dtype(series):
            # Integer with very low cardinality could be categorical, but keep
            # numerical unless it looks like a code (n_unique <= threshold).
            if n_unique <= self.max_categorical_unique and cardinality_ratio <= self.max_categorical_ratio:
                # Could be categorical-encoded; treat as categorical for features.
                return "categorical"
            return "numerical"

        # Object/string columns.
        if n_unique <= self.max_categorical_unique or cardinality_ratio <= self.max_categorical_ratio:
            return "categorical"
        return "text"

    @staticmethod
    def _is_boolean(non_null: pd.Series, n_unique: int) -> bool:
        if n_unique != 2:
            return False
        vals = set(non_null.unique().tolist())
        bool_sets = [
            {0, 1}, {0.0, 1.0}, {True, False},
            {"yes", "no"}, {"y", "n"}, {"true", "false"}, {"t", "f"},
            {"Yes", "No"}, {"True", "False"},
        ]
        for bs in bool_sets:
            if vals == bs or {str(v).lower() for v in vals} == {str(v).lower() for v in bs}:
                return True
        return False


# ---------------------------------------------------------------------------
# Task detection
# ---------------------------------------------------------------------------


class TaskDetector:
    """Classify the ML task (classification vs regression) from the target.

    Heuristics
    ----------
    - If target dtype is object/string/bool → classification.
    - If target has <= ``max_classes`` unique values → classification.
    - If unique-value ratio <= ``max_ratio`` → classification.
    - Otherwise → regression.
    """

    def __init__(self, max_classes: int = 20, max_ratio: float = 0.05):
        self.max_classes = max_classes
        self.max_ratio = max_ratio

    def detect(self, df: pd.DataFrame, target: Optional[str] = None) -> str:
        """Return ``"classification"`` or ``"regression"``.

        If *target* is None, guess the last column.
        """
        if target is None:
            target = df.columns[-1]
            logger.info("No target specified; assuming last column '%s'.", target)
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not in DataFrame.")

        series = df[target]
        non_null = series.dropna()
        n_unique = int(non_null.nunique())
        n_rows = len(non_null)

        # Object / string / bool → classification.
        if series.dtype == object or pd.api.types.is_bool_dtype(series):
            logger.info("Task=classification (target dtype=%s, n_unique=%d)", series.dtype, n_unique)
            return "classification"

        # Numeric target.
        if n_unique <= self.max_classes:
            logger.info("Task=classification (n_unique=%d <= %d)", n_unique, self.max_classes)
            return "classification"

        ratio = n_unique / n_rows if n_rows else 0.0
        if ratio <= self.max_ratio:
            logger.info("Task=classification (unique_ratio=%.4f <= %.4f)", ratio, self.max_ratio)
            return "classification"

        logger.info("Task=regression (n_unique=%d, unique_ratio=%.4f)", n_unique, ratio)
        return "regression"

    def detect_with_info(self, df: pd.DataFrame, target: Optional[str] = None) -> Dict[str, object]:
        """Return a dict with task type and diagnostic info."""
        if target is None:
            target = df.columns[-1]
        series = df[target]
        non_null = series.dropna()
        n_unique = int(non_null.nunique())
        n_rows = len(non_null)
        task = self.detect(df, target)
        return {
            "task": task,
            "target": target,
            "dtype": str(series.dtype),
            "n_unique": n_unique,
            "n_rows": n_rows,
            "unique_ratio": n_unique / n_rows if n_rows else 0.0,
        }


__all__ = ["ColumnInfo", "DetectionResult", "ColumnDetector", "TaskDetector"]
