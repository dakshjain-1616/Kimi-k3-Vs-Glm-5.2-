"""Unit tests for preprocessing: no NaNs, no leakage, reproducible splits."""

import numpy as np
import pandas as pd

from automl.detection.dataset_detector import detect_dataset
from automl.features.preprocessing import build_preprocessor
from automl.features.splits import split_data
from automl.core.config import FeatureEngineeringConfig


def _prep(df, target, task):
    meta = detect_dataset(df, target, task)
    cfg = FeatureEngineeringConfig()
    pre = build_preprocessor(meta, cfg)
    X, y = df.drop(columns=[target]), df[target]
    sp = split_data(X, y, task, seed=42)
    return meta, pre, sp


def test_no_nans_after_transform(clf_df):
    _, pre, sp = _prep(clf_df, "target", "classification")
    Xt = pre.fit_transform(sp["X_train"], sp["y_train"])
    Xv = pre.transform(sp["X_val"])
    Xte = pre.transform(sp["X_test"])
    for arr in (Xt, Xv, Xte):
        assert np.isnan(np.asarray(arr, dtype=float)).sum() == 0


def test_missing_values_imputed():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0] * 25,
                       "b": ["x", None, "y", "x"] * 25,
                       "target": [0, 1] * 50})
    _, pre, sp = _prep(df, "target", "classification")
    Xt = pre.fit_transform(sp["X_train"], sp["y_train"])
    assert np.isnan(Xt).sum() == 0


def test_no_leakage_between_train_and_full_fit(clf_df):
    meta = detect_dataset(clf_df, "target", "classification")
    cfg = FeatureEngineeringConfig()
    X = clf_df.drop(columns=["target"])
    pre_train = build_preprocessor(meta, cfg)
    sp = split_data(X, clf_df["target"], "classification", seed=42)
    pre_train.fit(sp["X_train"], sp["y_train"])
    pre_full = build_preprocessor(meta, cfg)
    pre_full.fit(X, clf_df["target"])
    m_train = pre_train.named_transformers_["numeric"].named_steps["scaler"].mean_
    m_full = pre_full.named_transformers_["numeric"].named_steps["scaler"].mean_
    assert not np.allclose(m_train, m_full)


def test_splits_reproducible_and_stratified(clf_df):
    X, y = clf_df.drop(columns=["target"]), clf_df["target"]
    s1 = split_data(X, y, "classification", seed=42)
    s2 = split_data(X, y, "classification", seed=42)
    assert s1["X_train"].equals(s2["X_train"])
    total = len(s1["X_train"]) + len(s1["X_val"]) + len(s1["X_test"])
    assert total == len(clf_df)
    # stratification: class ratio roughly preserved
    assert abs(s1["y_train"].mean() - y.mean()) < 0.1


def test_outlier_clipping():
    df = pd.DataFrame({
        "a": [1.0] * 95 + [1e6] * 5,
        "target": [0, 1] * 50,
    })
    _, pre, sp = _prep(df, "target", "classification")
    Xt = pre.fit_transform(sp["X_train"], sp["y_train"])
    # scaled values bounded — clip removed the 1e6 magnitude
    assert np.abs(Xt).max() < 100
