"""Data cleaner for mlforge — missing values, outliers, and duplicate removal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from ..utils import get_logger
from .detector import DetectionResult

logger = get_logger("data.cleaner")


@dataclass
class CleaningReport:
    """Summary of cleaning operations applied."""

    missing_imputed: dict
    outliers_handled: dict
    duplicates_removed: int
    rows_before: int
    rows_after: int


class DataCleaner:
    """Clean a DataFrame: handle missing values, outliers, and duplicates.

    Parameters
    ----------
    missing_strategy : str
        ``auto|mean|median|mode|knn|flag|drop``. ``auto`` picks mean for
        numeric, mode for categorical, and adds a missing-flag column when
        the missing ratio is high.
    outlier_strategy : str
        ``iqr|isolation_forest|none``.
    remove_duplicates : bool
        Whether to drop duplicate rows.
    """

    def __init__(
        self,
        missing_strategy: str = "auto",
        outlier_strategy: str = "iqr",
        remove_duplicates: bool = True,
        knn_neighbors: int = 5,
        iqr_factor: float = 1.5,
    ):
        self.missing_strategy = missing_strategy
        self.outlier_strategy = outlier_strategy
        self.remove_duplicates = remove_duplicates
        self.knn_neighbors = knn_neighbors
        self.iqr_factor = iqr_factor
        # Fitted state (for applying to new data).
        self._impute_values: dict = {}
        self._numeric_cols: List[str] = []
        self._categorical_cols: List[str] = []

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, detection: Optional[DetectionResult] = None) -> "DataCleaner":
        """Learn imputation values from *df* (no mutation of df)."""
        self._numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self._categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        self._impute_values = {}

        strategy = self.missing_strategy
        for col in self._numeric_cols:
            if df[col].isna().any():
                if strategy in ("mean", "auto"):
                    self._impute_values[col] = float(df[col].mean())
                elif strategy == "median":
                    self._impute_values[col] = float(df[col].median())
                elif strategy == "mode":
                    self._impute_values[col] = df[col].mode().iloc[0]
                else:
                    self._impute_values[col] = float(df[col].median())

        for col in self._categorical_cols:
            if df[col].isna().any():
                mode = df[col].mode()
                self._impute_values[col] = mode.iloc[0] if not mode.empty else "missing"
        logger.info("Cleaner fit: %d impute values learned", len(self._impute_values))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted cleaning to *df* and return a new DataFrame."""
        out = df.copy()
        missing_imputed = {}

        # Missing value handling.
        strategy = self.missing_strategy
        if strategy == "drop":
            out = out.dropna()
            missing_imputed = {"dropped_rows": int(len(df) - len(out))}
        elif strategy == "knn":
            out = self._impute_knn(out)
            missing_imputed = {"method": "knn"}
        else:
            for col, val in self._impute_values.items():
                if col in out.columns and out[col].isna().any():
                    n = int(out[col].isna().sum())
                    out[col] = out[col].fillna(val)
                    missing_imputed[col] = n
            # Flag strategy: add indicator columns.
            if strategy == "flag":
                for col in self._impute_values:
                    if col in df.columns and df[col].isna().any():
                        out[f"{col}_missing"] = df[col].isna().astype(int)

        # Outlier handling (numeric only).
        outliers_handled = {}
        if self.outlier_strategy == "iqr":
            for col in self._numeric_cols:
                if col in out.columns:
                    n_out = self._clip_iqr(out[col])
                    if n_out:
                        outliers_handled[col] = n_out
        elif self.outlier_strategy == "isolation_forest":
            n_out = self._isolation_forest(out)
            if n_out:
                outliers_handled = {"isolation_forest_removed": n_out}

        # Duplicate removal.
        dups = 0
        if self.remove_duplicates:
            dups = int(out.duplicated().sum())
            out = out.drop_duplicates().reset_index(drop=True)

        self._last_report = CleaningReport(
            missing_imputed=missing_imputed,
            outliers_handled=outliers_handled,
            duplicates_removed=dups,
            rows_before=len(df),
            rows_after=len(out),
        )
        logger.info("Cleaning done: rows %d -> %d, dups removed=%d",
                     len(df), len(out), dups)
        return out

    def fit_transform(self, df: pd.DataFrame, detection: Optional[DetectionResult] = None) -> pd.DataFrame:
        return self.fit(df, detection).transform(df)

    @property
    def report(self) -> CleaningReport:
        return getattr(self, "_last_report", CleaningReport({}, {}, 0, 0, 0))

    # ------------------------------------------------------------------
    def _clip_iqr(self, series: pd.Series) -> int:
        """Clip values outside [Q1 - k*IQR, Q3 + k*IQR]. Returns count clipped."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - self.iqr_factor * iqr
        upper = q3 + self.iqr_factor * iqr
        mask = (series < lower) | (series > upper)
        n = int(mask.sum())
        if n:
            series.clip(lower=lower, upper=upper, inplace=True)
        return n

    def _impute_knn(self, df: pd.DataFrame) -> pd.DataFrame:
        """KNN imputation for numeric columns (categorical → mode)."""
        from sklearn.impute import KNNImputer

        out = df.copy()
        num_cols = out.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols and out[num_cols].isna().any().any():
            imputer = KNNImputer(n_neighbors=min(self.knn_neighbors, len(out) - 1))
            out[num_cols] = imputer.fit_transform(out[num_cols])
        for col in self._categorical_cols:
            if col in out.columns and out[col].isna().any():
                mode = out[col].mode()
                out[col] = out[col].fillna(mode.iloc[0] if not mode.empty else "missing")
        return out

    def _isolation_forest(self, df: pd.DataFrame) -> int:
        """Remove outlier rows using IsolationForest on numeric columns."""
        from sklearn.ensemble import IsolationForest

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return 0
        sub = df[num_cols].copy()
        # Impute temporarily for the fit.
        sub = sub.fillna(sub.median())
        iso = IsolationForest(contamination=0.05, random_state=42)
        mask = iso.fit_predict(sub) == 1
        n_removed = int((~mask).sum())
        df.drop(df.index[~mask], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return n_removed


__all__ = ["DataCleaner", "CleaningReport"]
