"""Preprocessing pipeline — a single sklearn-compatible ColumnTransformer.

Engineering decisions:
- Numeric: median imputation (robust to outliers), optional IQR clipping,
  optional StandardScaler (tree models are scale-invariant but linear/SVM
  models need it; scaling is harmless for trees).
- Categorical: most-frequent imputation; one-hot for low cardinality,
  ordinal for high cardinality (controls dimensionality blow-up).
- Boolean: cast to int.
- Datetime: expanded into year/month/day/dayofweek numeric features by a
  custom transformer, then treated as numeric.
- ID-like and constant columns are dropped upstream (cleaning stage).

Leakage prevention: the pipeline is fitted ONLY on training data and then
used to transform validation/test data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from automl.core.config import FeatureEngineeringConfig
from automl.detection.dataset_detector import FeatureMetadata


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values to [Q1 - k*IQR, Q3 + k*IQR] learned on train data."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.q1_ = np.nanpercentile(X, 25, axis=0)
        self.q3_ = np.nanpercentile(X, 75, axis=0)
        iqr = self.q3_ - self.q1_
        self.lower_ = self.q1_ - self.factor * iqr
        self.upper_ = self.q3_ + self.factor * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class BooleanCaster(BaseEstimator, TransformerMixin):
    """Cast boolean-like columns to 0/1 floats."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Expand datetime columns into year/month/day/dayofweek numeric features."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.n_cols_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        parts = []
        for col in X.columns:
            dt = pd.to_datetime(X[col], errors="coerce", format="mixed")
            parts.append(pd.DataFrame({
                f"{col}_year": dt.dt.year,
                f"{col}_month": dt.dt.month,
                f"{col}_day": dt.dt.day,
                f"{col}_dayofweek": dt.dt.dayofweek,
            }))
        return pd.concat(parts, axis=1).to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        names = []
        for col in (input_features or range(self.n_cols_)):
            names += [f"{col}_year", f"{col}_month", f"{col}_day", f"{col}_dayofweek"]
        return np.array(names)


def build_preprocessor(meta: FeatureMetadata,
                       cfg: FeatureEngineeringConfig) -> ColumnTransformer:
    """Construct the ColumnTransformer from detected metadata + config."""
    transformers = []

    if meta.numeric_columns:
        steps = []
        if cfg.handle_missing:
            steps.append(("imputer", SimpleImputer(strategy=cfg.numeric_impute_strategy)))
        if cfg.clip_outliers:
            steps.append(("outliers", OutlierClipper(factor=cfg.outlier_iqr_factor)))
        if cfg.scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(steps) if steps else "passthrough",
                             meta.numeric_columns))

    if meta.boolean_columns:
        transformers.append(("boolean", BooleanCaster(), meta.boolean_columns))

    if meta.datetime_columns:
        dt_steps = [("extract", DatetimeFeatureExtractor())]
        if cfg.handle_missing:
            dt_steps.append(("imputer", SimpleImputer(strategy="median")))
        transformers.append(("datetime", Pipeline(dt_steps), meta.datetime_columns))

    if meta.categorical_columns:
        low_card = [c for c in meta.categorical_columns
                    if meta.cardinality.get(c, 0) <= cfg.low_cardinality_threshold]
        high_card = [c for c in meta.categorical_columns if c not in low_card]

        cat_impute = SimpleImputer(strategy=cfg.categorical_impute_strategy,
                                   fill_value="missing")
        if low_card:
            transformers.append(("categorical_onehot", Pipeline([
                ("imputer", cat_impute),
                ("onehot", OneHotEncoder(handle_unknown="ignore",
                                         sparse_output=False)),
            ]), low_card))
        if high_card:
            transformers.append(("categorical_ordinal", Pipeline([
                ("imputer", SimpleImputer(strategy=cfg.categorical_impute_strategy,
                                          fill_value="missing")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                           unknown_value=-1)),
            ]), high_card))

    if not transformers:
        raise ValueError("No usable feature columns after detection")

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
