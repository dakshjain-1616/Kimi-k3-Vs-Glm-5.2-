"""Unit tests for model factory and wrappers."""

import numpy as np
import pandas as pd
import pytest

from mlforge.models.factory import ModelFactory


CLASSIFICATION_MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "extra_trees",
    "gradient_boosting",
    "svm",
]

REGRESSION_MODELS = [
    "linear_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "extra_trees",
    "gradient_boosting",
    "svm",
]


@pytest.fixture
def small_cls_data():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


@pytest.fixture
def small_reg_data():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)
    y = X[:, 0] * 2 + X[:, 1] * 3 + rng.randn(50) * 0.1
    return X, y


class TestModelFactory:
    def test_create_random_forest(self):
        model = ModelFactory.create("random_forest", "classification")
        assert model is not None
        assert model.task == "classification"

    def test_available_models(self):
        models = ModelFactory.available_models("classification")
        assert "random_forest" in models

    def test_invalid_model_raises(self):
        with pytest.raises((ValueError, KeyError)):
            ModelFactory.create("nonexistent_model", "classification")


class TestClassificationModels:
    @pytest.mark.parametrize("model_name", CLASSIFICATION_MODELS)
    def test_fit_predict(self, model_name, small_cls_data):
        X, y = small_cls_data
        model = ModelFactory.create(model_name, "classification")
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert set(np.unique(preds)).issubset({0, 1})

    @pytest.mark.parametrize("model_name", ["random_forest", "logistic_regression"])
    def test_predict_proba(self, model_name, small_cls_data):
        X, y = small_cls_data
        model = ModelFactory.create(model_name, "classification")
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(y), 2)


class TestRegressionModels:
    @pytest.mark.parametrize("model_name", REGRESSION_MODELS)
    def test_fit_predict(self, model_name, small_reg_data):
        X, y = small_reg_data
        model = ModelFactory.create(model_name, "regression")
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(y)
        assert preds.dtype.kind == "f"


class TestModelWrapper:
    def test_get_set_params(self, small_cls_data):
        X, y = small_cls_data
        model = ModelFactory.create("random_forest", "classification")
        params = model.get_params()
        assert isinstance(params, dict)
        model.set_params(n_estimators=50)
        assert model.get_params()["n_estimators"] == 50

    def test_feature_importances(self, small_cls_data):
        X, y = small_cls_data
        model = ModelFactory.create("random_forest", "classification")
        model.fit(X, y)
        fi = model.feature_importances_
        assert fi is not None
        assert len(fi) == 4

    def test_classes_(self, small_cls_data):
        X, y = small_cls_data
        model = ModelFactory.create("random_forest", "classification")
        model.fit(X, y)
        assert list(model.classes_) == [0, 1]
