"""Unit tests for data detector, loader, and cleaner."""

import numpy as np
import pandas as pd
import pytest

from mlforge.data.detector import ColumnDetector, TaskDetector, DetectionResult
from mlforge.data.cleaner import DataCleaner


class TestColumnDetector:
    def test_detect_types(self, classification_data):
        det = ColumnDetector()
        result = det.detect(classification_data, target="target")
        assert isinstance(result, DetectionResult)
        assert "age" in result.columns
        assert result.columns["age"].semantic_type == "numerical"
        assert result.columns["city"].semantic_type == "categorical"
        assert result.columns["is_member"].semantic_type == "boolean"

    def test_target_excluded_from_features(self, classification_data):
        det = ColumnDetector()
        result = det.detect(classification_data, target="target")
        assert "target" not in result.numerical
        assert "target" not in result.categorical

    def test_missing_values_detected(self):
        df = pd.DataFrame({"a": [1, 2, None, 4], "b": ["x", "y", "z", "w"]})
        det = ColumnDetector()
        result = det.detect(df)
        assert result.columns["a"].n_missing == 1

    def test_summary_string(self, classification_data):
        det = ColumnDetector()
        result = det.detect(classification_data, target="target")
        s = result.summary()
        assert isinstance(s, str)
        assert len(s) > 0


class TestTaskDetector:
    def test_classification_detection(self, classification_data):
        td = TaskDetector()
        task = td.detect(classification_data, target="target")
        assert task == "classification"

    def test_regression_detection(self, regression_data):
        td = TaskDetector()
        task = td.detect(regression_data, target="target")
        assert task == "regression"

    def test_detect_with_info(self, classification_data):
        td = TaskDetector()
        info = td.detect_with_info(classification_data, target="target")
        assert info["task"] == "classification"
        assert "n_unique" in info


class TestDataCleaner:
    def test_fit_transform_no_missing(self, classification_data):
        cleaner = DataCleaner()
        out = cleaner.fit_transform(classification_data)
        assert isinstance(out, pd.DataFrame)
        assert len(out) <= len(classification_data)

    def test_handles_missing_values(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, None, 4.0, 5.0],
            "b": ["x", "y", None, "z", "x"],
            "target": [0, 1, 0, 1, 0],
        })
        cleaner = DataCleaner()
        out = cleaner.fit_transform(df)
        assert out.isnull().sum().sum() == 0

    def test_report(self, classification_data):
        cleaner = DataCleaner()
        cleaner.fit_transform(classification_data)
        report = cleaner.report  # property, not method
        assert hasattr(report, "rows_before")
        assert hasattr(report, "rows_after")
