"""Config-driven preprocessing pipeline builder.

``build_preprocessor(profile, config)`` returns a sklearn ColumnTransformer
that handles imputation, outlier clipping, datetime expansion, encoding and
scaling. Everything is fit on training data only (inside Pipelines/CV) so
there is no leakage.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from mlforge.core.config import FeatureConfig
from mlforge.core.logging import get_logger
from mlforge.data.profiler import DatasetProfile
from mlforge.preprocessing.transformers import (
    DatetimeExpander,
    FrequencyEncoder,
    OutlierClipper,
)

logger = get_logger("preprocessing.builder")

_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def _numeric_pipeline(cfg: FeatureConfig) -> Pipeline:
    steps = []
    if cfg.numeric_imputation == "constant":
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=0.0)))
    else:
        steps.append(("impute", SimpleImputer(strategy=cfg.numeric_imputation)))
    if cfg.outlier_clipping:
        steps.append(("clip", OutlierClipper(iqr_multiplier=cfg.outlier_iqr_multiplier)))
    if cfg.scaling != "none":
        steps.append(("scale", _SCALERS[cfg.scaling]()))
    return Pipeline(steps)


def _low_card_pipeline(cfg: FeatureConfig) -> Pipeline:
    if cfg.categorical_imputation == "constant":
        imputer = SimpleImputer(strategy="constant", fill_value="missing")
    else:
        imputer = SimpleImputer(strategy="most_frequent")
    return Pipeline(
        [
            ("impute", imputer),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def _high_card_pipeline(cfg: FeatureConfig) -> Pipeline:
    imputer = SimpleImputer(strategy="constant", fill_value="missing")
    if cfg.high_cardinality_encoding == "frequency":
        encoder = FrequencyEncoder()
    else:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return Pipeline([("impute", imputer), ("encode", encoder)])


def _to_object(X):
    """Cast boolean/mixed arrays to object dtype (SimpleImputer rejects bool)."""
    import pandas as pd

    return pd.DataFrame(X).astype("object").to_numpy()


def _bool_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("cast", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )


def build_preprocessor(profile: DatasetProfile, cfg: FeatureConfig):
    """Assemble a ColumnTransformer from the dataset profile + feature config.

    Optionally wrapped in a Pipeline with a VarianceThreshold selector when
    ``cfg.feature_selection`` is enabled.
    """
    low_card = [
        c for c in profile.categorical_columns if c not in profile.high_cardinality_columns
    ]
    high_card = list(profile.high_cardinality_columns)

    transformers = []
    if profile.numeric_columns:
        transformers.append(("numeric", _numeric_pipeline(cfg), profile.numeric_columns))
    if low_card:
        transformers.append(("low_card", _low_card_pipeline(cfg), low_card))
    if high_card:
        transformers.append(("high_card", _high_card_pipeline(cfg), high_card))
    if profile.boolean_columns:
        transformers.append(("boolean", _bool_pipeline(), profile.boolean_columns))
    if profile.datetime_columns and cfg.datetime_expansion:
        transformers.append(("datetime", DatetimeExpander(), profile.datetime_columns))

    if not transformers:
        raise ValueError("No usable feature columns found to build a preprocessor")

    ct = ColumnTransformer(transformers=transformers, remainder="drop", n_jobs=None)

    if cfg.feature_selection:
        preprocessor = Pipeline(
            [
                ("columns", ct),
                ("select", VarianceThreshold(threshold=cfg.feature_selection_threshold)),
            ]
        )
    else:
        preprocessor = ct

    logger.info(
        "Built preprocessor: numeric=%d low_card=%d high_card=%d bool=%d datetime=%d "
        "selection=%s",
        len(profile.numeric_columns),
        len(low_card),
        len(high_card),
        len(profile.boolean_columns),
        len(profile.datetime_columns),
        cfg.feature_selection,
    )
    return preprocessor
