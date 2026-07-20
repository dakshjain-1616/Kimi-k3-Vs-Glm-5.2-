"""Unit tests for automatic dataset detection and validation."""

import numpy as np
import pandas as pd
import pytest

from automl.detection.dataset_detector import detect_dataset, detect_task
from automl.core.exceptions import DetectionError
from automl.validation.data_validator import validate_dataset


def test_detect_classification(clf_df):
    meta = detect_dataset(clf_df, "target")
    assert meta.task == "classification"
    assert "num_a" in meta.numeric_columns
    assert "cat_b" in meta.categorical_columns
    assert meta.target_column == "target"


def test_detect_regression(reg_df):
    meta = detect_dataset(reg_df, "target")
    assert meta.task == "regression"


def test_auto_target_detection(clf_df):
    # 'target' is a well-known name -> auto-detected
    meta = detect_dataset(clf_df)
    assert meta.target_column == "target"


def test_empty_dataset_raises():
    with pytest.raises(DetectionError):
        detect_dataset(pd.DataFrame())


def test_missing_target_raises(clf_df):
    with pytest.raises(DetectionError):
        detect_dataset(clf_df, target_column="nope")


def test_id_column_detection():
    df = pd.DataFrame({
        "user_id": [f"u{i}" for i in range(100)],
        "x": np.random.RandomState(0).randn(100),
        "target": [0, 1] * 50,
    })
    meta = detect_dataset(df, "target")
    assert "user_id" in meta.id_columns
    assert "user_id" not in meta.feature_columns


def test_boolean_and_datetime_detection():
    df = pd.DataFrame({
        "flag": [True, False] * 50,
        "when": pd.date_range("2020-01-01", periods=100).astype(str),
        "x": np.random.RandomState(1).randn(100),
        "target": [0, 1] * 50,
    })
    meta = detect_dataset(df, "target")
    assert "flag" in meta.boolean_columns
    assert "when" in meta.datetime_columns


def test_validation_flags_duplicates_and_constants(clf_df):
    df = pd.concat([clf_df, clf_df.iloc[[0]]], ignore_index=True)
    df["constant"] = 1
    meta = detect_dataset(df, "target")
    report = validate_dataset(df, meta)
    checks = {f.check for f in report.findings}
    assert "duplicate_rows" in checks
    assert "constant_column" in checks
    assert report.passed


def test_validation_fails_on_single_class_target():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                       "target": [1] * 10})
    meta = detect_dataset(df, "target")
    report = validate_dataset(df, meta)
    assert not report.passed
