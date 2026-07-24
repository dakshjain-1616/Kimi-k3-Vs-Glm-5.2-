"""DatasetProfiler: automatic task-type, column-type and target detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from mlforge.core.logging import get_logger

logger = get_logger("data.profiler")

CLASSIFICATION_MAX_UNIQUE = 20  # numeric target with <= this many uniques => classification


@dataclass
class DatasetProfile:
    """Everything downstream layers need to know about a dataset."""

    target: str
    task_type: str  # 'classification' | 'regression'
    n_classes: Optional[int]
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    boolean_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    high_cardinality_columns: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_features: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    imbalance_ratio: Optional[float] = None  # majority/minority
    target_dtype: str = ""
    missing_by_column: dict[str, float] = field(default_factory=dict)

    @property
    def feature_columns(self) -> list[str]:
        return (
            self.numeric_columns
            + self.categorical_columns
            + self.boolean_columns
            + self.datetime_columns
        )

    @property
    def is_classification(self) -> bool:
        return self.task_type == "classification"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "task_type": self.task_type,
            "n_classes": self.n_classes,
            "numeric_columns": self.numeric_columns,
            "categorical_columns": self.categorical_columns,
            "boolean_columns": self.boolean_columns,
            "datetime_columns": self.datetime_columns,
            "high_cardinality_columns": self.high_cardinality_columns,
            "n_rows": self.n_rows,
            "n_features": self.n_features,
            "class_distribution": self.class_distribution,
            "imbalance_ratio": self.imbalance_ratio,
            "target_dtype": self.target_dtype,
            "missing_by_column": self.missing_by_column,
        }


class DatasetProfiler:
    """Infer task type, column types and imbalance statistics."""

    def __init__(self, max_onehot_cardinality: int = 12) -> None:
        self.max_onehot_cardinality = max_onehot_cardinality

    # ------------------------------------------------------------------
    def profile(
        self,
        df: pd.DataFrame,
        target: Optional[str] = None,
        task_type: str = "auto",
    ) -> DatasetProfile:
        if target is None:
            target = df.columns[-1]
            logger.warning(
                "No target specified — guessing last column '%s'. "
                "Set dataset.target in your config to silence this.",
                target,
            )
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not in dataframe columns")

        y = df[target].dropna()
        inferred = self._infer_task_type(y) if task_type == "auto" else task_type
        n_classes = int(y.nunique()) if inferred == "classification" else None

        features = df.drop(columns=[target])
        numeric, categorical, boolean, datetime_cols, high_card = [], [], [], [], []
        for col in features.columns:
            s = features[col]
            if ptypes.is_datetime64_any_dtype(s):
                datetime_cols.append(col)
            elif ptypes.is_bool_dtype(s):
                boolean_cols_add = boolean.append(col)  # noqa: F841
            elif ptypes.is_numeric_dtype(s):
                numeric.append(col)
            else:
                categorical.append(col)
                if s.nunique(dropna=True) > self.max_onehot_cardinality:
                    high_card.append(col)

        class_distribution: dict[str, int] = {}
        imbalance_ratio: Optional[float] = None
        if inferred == "classification":
            counts = y.value_counts()
            class_distribution = {str(k): int(v) for k, v in counts.items()}
            if len(counts) > 1 and counts.min() > 0:
                imbalance_ratio = round(float(counts.max() / counts.min()), 3)

        miss = df.isna().mean()
        profile = DatasetProfile(
            target=target,
            task_type=inferred,
            n_classes=n_classes,
            numeric_columns=numeric,
            categorical_columns=categorical,
            boolean_columns=boolean,
            datetime_columns=datetime_cols,
            high_cardinality_columns=high_card,
            n_rows=len(df),
            n_features=features.shape[1],
            class_distribution=class_distribution,
            imbalance_ratio=imbalance_ratio,
            target_dtype=str(df[target].dtype),
            missing_by_column={c: round(float(v), 4) for c, v in miss.items() if v > 0},
        )
        logger.info(
            "Profiled dataset: task=%s target=%s classes=%s features=%d "
            "(num=%d cat=%d bool=%d dt=%d) imbalance=%s",
            profile.task_type,
            profile.target,
            profile.n_classes,
            profile.n_features,
            len(numeric),
            len(categorical),
            len(boolean),
            len(datetime_cols),
            profile.imbalance_ratio,
        )
        return profile

    # ------------------------------------------------------------------
    @staticmethod
    def _infer_task_type(y: pd.Series) -> str:
        if ptypes.is_bool_dtype(y) or ptypes.is_object_dtype(y) or isinstance(
            y.dtype, pd.CategoricalDtype
        ):
            return "classification"
        if ptypes.is_float_dtype(y):
            # floats that are actually integer-coded labels
            if np.allclose(y, y.round()) and y.nunique() <= CLASSIFICATION_MAX_UNIQUE:
                return "classification"
            return "regression"
        if ptypes.is_integer_dtype(y):
            return "classification" if y.nunique() <= CLASSIFICATION_MAX_UNIQUE else "regression"
        return "regression"
