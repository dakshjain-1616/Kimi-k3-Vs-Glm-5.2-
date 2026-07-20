"""Unit tests for explainability (SHAP + feature importance)."""

import numpy as np
import pandas as pd
import pytest

from mlforge.models.factory import ModelFactory
from mlforge.explainability.importance import FeatureImportance


@pytest.fixture
def trained_rf():
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(80, 5), columns=[f"feat_{i}" for i in range(5)])
    y = (X["feat_0"] + X["feat_1"] > 0).astype(int)
    model = ModelFactory.create("random_forest", "classification")
    model.fit(X, y)
    return model, X, y


class TestFeatureImportance:
    def test_native_importance(self, trained_rf):
        model, X, y = trained_rf
        fi = FeatureImportance(report_dir="/tmp/mlforge_test_reports")
        result = fi.native_importance(model, feature_names=list(X.columns))
        assert isinstance(result, dict)
        assert len(result) == 5
        assert all(isinstance(v, float) for v in result.values())

    def test_permutation_importance(self, trained_rf):
        model, X, y = trained_rf
        fi = FeatureImportance(report_dir="/tmp/mlforge_test_reports")
        result = fi.permutation_importance(model, X, y, scoring="accuracy")
        assert isinstance(result, dict)
        assert len(result) == 5
        # At least one feature should have non-zero importance
        assert any(abs(v) > 0 for v in result.values())

    def test_permutation_importance_nonempty(self, trained_rf):
        """Critical test: permutation importance must return non-empty dict."""
        model, X, y = trained_rf
        fi = FeatureImportance(report_dir="/tmp/mlforge_test_reports")
        result = fi.permutation_importance(model, X, y)
        assert result is not None
        assert len(result) > 0
        assert not all(v == 0 for v in result.values())

    def test_native_importance_lightgbm(self):
        rng = np.random.RandomState(42)
        X = pd.DataFrame(rng.randn(80, 5), columns=[f"feat_{i}" for i in range(5)])
        y = (X["feat_0"] > 0).astype(int)
        model = ModelFactory.create("lightgbm", "classification")
        model.fit(X, y)
        fi = FeatureImportance(report_dir="/tmp/mlforge_test_reports")
        result = fi.native_importance(model, feature_names=list(X.columns))
        assert len(result) == 5
        assert any(v > 0 for v in result.values())
