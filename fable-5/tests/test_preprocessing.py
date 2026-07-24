"""Unit tests: transformers + preprocessing builder."""

import numpy as np
import pandas as pd

from mlforge.core.config import FeatureConfig
from mlforge.data import DatasetProfiler
from mlforge.preprocessing import build_preprocessor
from mlforge.preprocessing.transformers import (
    DatetimeExpander,
    FrequencyEncoder,
    OutlierClipper,
)


def test_outlier_clipper_learns_bounds_on_fit():
    train = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
    clipper = OutlierClipper(iqr_multiplier=1.5).fit(train)
    out = clipper.transform(np.array([[500.0], [-500.0]]))
    assert out.max() <= clipper.upper_[0]
    assert out.min() >= clipper.lower_[0]


def test_frequency_encoder_unseen_maps_to_zero():
    X = pd.DataFrame({"c": ["a", "a", "b"]})
    enc = FrequencyEncoder().fit(X)
    out = enc.transform(pd.DataFrame({"c": ["a", "zzz"]}))
    assert out[0, 0] > 0
    assert out[1, 0] == 0.0


def test_datetime_expander_shapes():
    X = pd.DataFrame({"d": pd.to_datetime(["2024-01-02 03:00", "2024-06-30 12:30"])})
    exp = DatetimeExpander().fit(X)
    out = exp.transform(X)
    assert out.shape == (2, 5)
    assert list(exp.get_feature_names_out(["d"]))[0] == "d_year"


def test_builder_no_nans_after_transform(synthetic_classification_df):
    profile = DatasetProfiler().profile(synthetic_classification_df, target="target")
    pre = build_preprocessor(profile, FeatureConfig())
    X = synthetic_classification_df.drop(columns=["target"])
    Xt = pre.fit_transform(X)
    assert not np.isnan(np.asarray(Xt, dtype=float)).any()
    assert len(pre.get_feature_names_out()) == Xt.shape[1]
