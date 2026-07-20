"""Feature encoding for mlforge — OneHot, Ordinal, Target, Frequency encoders.

Encoders auto-select based on cardinality and are wrapped as sklearn
transformers so they compose cleanly inside a ColumnTransformer / Pipeline.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from ..utils import get_logger

logger = get_logger("features.encoding")


# ---------------------------------------------------------------------------
# Target encoder (fit on train only to prevent leakage)
# ---------------------------------------------------------------------------


class TargetEncoder(BaseEstimator, TransformerMixin):
    """Mean-target encoding with optional smoothing.

    For each category value, the encoded value is a smoothed mean of the
    target:

        encoded = (n * mean + alpha * global_mean) / (n + alpha)

    where ``alpha`` controls the smoothing strength. Higher ``alpha`` pulls
    estimates toward the global mean (useful for rare categories).
    """

    def __init__(self, alpha: float = 10.0, cols: Optional[List[str]] = None):
        self.alpha = alpha
        self.cols = cols
        self.maps_ = {}
        self.global_mean_ = 0.0

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        if y is None:
            raise ValueError("TargetEncoder requires a target (y).")
        self.global_mean_ = float(y.mean())
        self.maps_ = {}
        cols = self.cols if self.cols is not None else X.columns.tolist()
        for col in cols:
            stats = pd.DataFrame({"cat": X[col], "y": y}).groupby("cat")["y"].agg(["mean", "count"])
            smoothed = (stats["count"] * stats["mean"] + self.alpha * self.global_mean_) / (
                stats["count"] + self.alpha
            )
            self.maps_[col] = smoothed.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, mapping in self.maps_.items():
            if col in out.columns:
                out[col] = out[col].map(mapping).fillna(self.global_mean_).astype(float)
        return out


# ---------------------------------------------------------------------------
# Frequency encoder
# ---------------------------------------------------------------------------


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categories by their frequency (count) in the training set."""

    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols
        self.maps_ = {}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        self.maps_ = {}
        cols = self.cols if self.cols is not None else X.columns.tolist()
        for col in cols:
            self.maps_[col] = X[col].value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col, mapping in self.maps_.items():
            if col in out.columns:
                out[col] = out[col].map(mapping).fillna(0).astype(float)
        return out


# ---------------------------------------------------------------------------
# Auto-encoder selector
# ---------------------------------------------------------------------------


def select_encoder(
    n_unique: int,
    strategy: str = "auto",
    max_onehot_cardinality: int = 10,
    ordinal_threshold: int = 30,
) -> str:
    """Return the name of the encoder to use for a categorical column.

    Parameters
    ----------
    n_unique : int
        Number of unique values in the column.
    strategy : str
        ``auto|onehot|ordinal|target|frequency``.
    max_onehot_cardinality : int
        Max cardinality for one-hot encoding.
    ordinal_threshold : int
        Max cardinality for ordinal encoding.

    Returns
    -------
    str
        One of ``onehot|ordinal|target|frequency``.
    """
    if strategy != "auto":
        return strategy
    if n_unique <= max_onehot_cardinality:
        return "onehot"
    if n_unique <= ordinal_threshold:
        return "ordinal"
    return "target"


def build_encoder(name: str, **kwargs) -> BaseEstimator:
    """Instantiate an encoder by name."""
    if name == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, **kwargs)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, **kwargs)
    if name == "target":
        return TargetEncoder(**kwargs)
    if name == "frequency":
        return FrequencyEncoder(**kwargs)
    raise ValueError(f"Unknown encoder '{name}'")


__all__ = [
    "TargetEncoder",
    "FrequencyEncoder",
    "select_encoder",
    "build_encoder",
]
