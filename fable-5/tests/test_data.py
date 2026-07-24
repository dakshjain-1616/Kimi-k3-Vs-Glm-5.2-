"""Unit tests: loader, validator, profiler."""

import pandas as pd
import pytest

from mlforge.data import DatasetProfiler, DataValidator, load_dataset


def test_load_csv(tmp_path, synthetic_classification_df):
    p = tmp_path / "d.csv"
    synthetic_classification_df.to_csv(p, index=False)
    df = load_dataset(str(p))
    assert df.shape == synthetic_classification_df.shape


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_dataset("nope.csv")


def test_load_unknown_builtin_raises():
    with pytest.raises(ValueError, match="Unknown builtin"):
        load_dataset("builtin:not_a_dataset")


def test_profiler_classification(synthetic_classification_df):
    profile = DatasetProfiler().profile(synthetic_classification_df, target="target")
    assert profile.task_type == "classification"
    assert profile.n_classes == 2
    assert "x1" in profile.numeric_columns
    assert "cat" in profile.categorical_columns
    assert "flag" in profile.boolean_columns
    assert profile.imbalance_ratio is not None


def test_profiler_regression(synthetic_regression_df):
    profile = DatasetProfiler().profile(synthetic_regression_df, target="y")
    assert profile.task_type == "regression"
    assert profile.n_classes is None


def test_profiler_bad_target(synthetic_classification_df):
    with pytest.raises(ValueError, match="not in dataframe"):
        DatasetProfiler().profile(synthetic_classification_df, target="nope")


def test_validator_flags_issues():
    df = pd.DataFrame({"a": [1] * 40, "y": [0] * 40})
    report = DataValidator().validate(df, target="y")
    assert not report.is_valid  # constant target is an issue
    assert "a" in report.constant_columns


def test_validator_passes_clean_data(synthetic_classification_df):
    report = DataValidator().validate(synthetic_classification_df, target="target")
    assert report.is_valid
