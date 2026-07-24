"""Custom sklearn-compatible transformers.

All transformers learn parameters in ``fit`` (on training folds only) and
apply them in ``transform`` — guaranteeing leakage prevention when used
inside sklearn Pipelines with cross-validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values to [Q1 - k*IQR, Q3 + k*IQR] learned on train data."""

    def __init__(self, iqr_multiplier: float = 3.0):
        self.iqr_multiplier = iqr_multiplier

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.iqr_multiplier * iqr
        self.upper_ = q3 + self.iqr_multiplier * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode high-cardinality categoricals by their training-set frequency.

    Unseen categories at transform time map to 0.0.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.freq_maps_ = []
        n = len(X)
        for col in X.columns:
            counts = X[col].astype("object").value_counts(dropna=True)
            self.freq_maps_.append((counts / n).to_dict())
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros(X.shape, dtype=float)
        for i, col in enumerate(X.columns):
            out[:, i] = X[col].astype("object").map(self.freq_maps_[i]).fillna(0.0).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray([f"{c}_freq" for c in input_features])
        return np.asarray([f"x{i}_freq" for i in range(len(self.freq_maps_))])


class DatetimeExpander(BaseEstimator, TransformerMixin):
    """Expand datetime columns into numeric parts (year, month, day, dow, hour)."""

    PARTS = ("year", "month", "day", "dayofweek", "hour")

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        frames = []
        for col in X.columns:
            s = pd.to_datetime(X[col], errors="coerce")
            frames.append(
                pd.DataFrame(
                    {
                        f"{col}_year": s.dt.year,
                        f"{col}_month": s.dt.month,
                        f"{col}_day": s.dt.day,
                        f"{col}_dayofweek": s.dt.dayofweek,
                        f"{col}_hour": s.dt.hour,
                    }
                )
            )
        result = pd.concat(frames, axis=1)
        return result.fillna(-1).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        cols = input_features if input_features is not None else self.columns_
        return np.asarray([f"{c}_{p}" for c in cols for p in self.PARTS])
