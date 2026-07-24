"""Unit tests: model zoo + registry."""

import numpy as np
import pytest

from mlforge.models.registry import ModelRegistry


def test_registry_classification_has_at_least_six_models():
    models = ModelRegistry.get_models("classification")
    assert len(models) >= 6
    assert "logistic_regression" in models
    assert "xgboost" in models


def test_registry_regression_has_at_least_six_models():
    models = ModelRegistry.get_models("regression")
    assert len(models) >= 6
    assert "ridge" in models
    assert "logistic_regression" not in models


def test_registry_include_exclude():
    models = ModelRegistry.get_models("classification", include=["svm", "lightgbm"])
    assert set(models) == {"svm", "lightgbm"}
    models = ModelRegistry.get_models("classification", exclude=["svm"])
    assert "svm" not in models


def test_wrapper_rejects_wrong_task():
    from mlforge.models.zoo import LogisticRegressionWrapper

    with pytest.raises(ValueError):
        LogisticRegressionWrapper("regression")


def test_each_classifier_fits_tiny_data():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    for key, wrapper in ModelRegistry.get_models("classification").items():
        est = wrapper.build(wrapper.default_params(), seed=0)
        est.fit(X, y)
        preds = est.predict(X)
        assert preds.shape == (60,), f"{key} bad predict shape"
