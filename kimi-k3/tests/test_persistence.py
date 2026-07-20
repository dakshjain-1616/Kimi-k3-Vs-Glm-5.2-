"""Unit tests for persistence and inference."""

import numpy as np
import pandas as pd
import pytest

from automl.core.exceptions import InferenceError
from automl.detection.dataset_detector import detect_dataset
from automl.features.preprocessing import build_preprocessor
from automl.models.registry import get_applicable_models
from automl.persistence.registry import load_model_bundle, save_model_bundle
from automl.inference.predictor import Predictor


@pytest.fixture()
def bundle_path(clf_df, tmp_path):
    from automl.core.config import FeatureEngineeringConfig
    meta = detect_dataset(clf_df, "target", "classification")
    pre = build_preprocessor(meta, FeatureEngineeringConfig())
    X, y = clf_df.drop(columns=["target"]), clf_df["target"]
    Xt = pre.fit_transform(X, y)
    model = get_applicable_models("classification")["random_forest"].build(
        seed=42, task="classification").fit(Xt, y)
    return save_model_bundle(model, pre, meta, {"accuracy": 0.9}, {"n_estimators": 200},
                             {"random_seed": 42}, {"n_train": len(y)},
                             tmp_path / "models", name="test_model")


def test_bundle_roundtrip(bundle_path, clf_df):
    bundle = load_model_bundle(bundle_path)
    assert "model" in bundle and "preprocessor" in bundle
    assert bundle["metrics"]["accuracy"] == 0.9
    assert (bundle_path.parent / "test_model_metadata.json").exists()
    assert (bundle_path.parent / "registry.json").exists()


def test_predictor_predicts(bundle_path, clf_df):
    p = Predictor.load(bundle_path)
    out = p.predict_frame(clf_df.drop(columns=["target"]).head(10))
    assert len(out) == 10
    assert set(out["prediction"]).issubset({0, 1})
    assert ((out["probability"] >= 0) & (out["probability"] <= 1)).all()


def test_predictor_schema_validation(bundle_path):
    p = Predictor.load(bundle_path)
    with pytest.raises(InferenceError):
        p.predict(pd.DataFrame({"wrong_col": [1, 2, 3]}))


def test_predictor_missing_file():
    with pytest.raises(InferenceError):
        Predictor.load("nope.joblib")
