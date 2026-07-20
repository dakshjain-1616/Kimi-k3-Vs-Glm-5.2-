"""Unit tests for model persistence (ModelStore + metadata)."""

import json
import os
from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from mlforge.persistence.model_store import ModelStore
from mlforge.persistence.metadata import ModelMetadata


@pytest.fixture
def dummy_pipeline():
    return Pipeline([("clf", RandomForestClassifier(n_estimators=5, random_state=42))])


@pytest.fixture
def dummy_metadata():
    return ModelMetadata(
        model_id="test_model_001",
        model_name="random_forest",
        task_type="classification",
        metrics={"accuracy": 0.9},
        feature_info={},
        feature_names=["a", "b", "c"],
        target="target",
        params={"n_estimators": 5},
        config_snapshot={},
        timestamp="2024-01-01T00:00:00",
        version="0.1.0",
    )


class TestModelStore:
    def test_save_and_load(self, tmp_path, dummy_pipeline, dummy_metadata):
        # Fit the pipeline so it can be saved/loaded
        import numpy as np
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        dummy_pipeline.fit(X, y)

        store = ModelStore(model_dir=str(tmp_path))
        # Pass model_id explicitly to avoid auto-generation
        store.save(dummy_pipeline, dummy_metadata, model_id="test_model_001")

        # Check files exist
        model_path = tmp_path / "test_model_001"
        assert (model_path / "pipeline.joblib").exists()
        assert (model_path / "metadata.json").exists()

        # Load back
        pipeline, metadata = store.load("test_model_001")
        assert metadata.model_id == "test_model_001"
        assert metadata.model_name == "random_forest"
        assert hasattr(pipeline, "predict")

    def test_list_models(self, tmp_path, dummy_pipeline, dummy_metadata):
        import numpy as np
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        dummy_pipeline.fit(X, y)

        store = ModelStore(model_dir=str(tmp_path))
        store.save(dummy_pipeline, dummy_metadata, model_id="test_model_001")
        models = store.list_models()
        assert len(models) >= 1
        assert models[0]["model_id"] == "test_model_001"

    def test_get_latest(self, tmp_path, dummy_pipeline, dummy_metadata):
        import numpy as np
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        dummy_pipeline.fit(X, y)

        store = ModelStore(model_dir=str(tmp_path))
        store.save(dummy_pipeline, dummy_metadata, model_id="test_model_001")
        latest = store.get_latest()
        assert latest == "test_model_001"

    def test_delete(self, tmp_path, dummy_pipeline, dummy_metadata):
        import numpy as np
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        dummy_pipeline.fit(X, y)

        store = ModelStore(model_dir=str(tmp_path))
        store.save(dummy_pipeline, dummy_metadata, model_id="test_model_001")
        store.delete("test_model_001")
        assert not (tmp_path / "test_model_001").exists()

    def test_load_metadata_only(self, tmp_path, dummy_pipeline, dummy_metadata):
        import numpy as np
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        dummy_pipeline.fit(X, y)

        store = ModelStore(model_dir=str(tmp_path))
        store.save(dummy_pipeline, dummy_metadata, model_id="test_model_001")
        meta = store.load_metadata("test_model_001")
        assert meta.model_name == "random_forest"


class TestModelMetadata:
    def test_metadata_serialization(self, dummy_metadata):
        d = dummy_metadata.to_dict() if hasattr(dummy_metadata, "to_dict") else dummy_metadata.__dict__
        assert d["model_name"] == "random_forest"
        # Should be JSON serializable
        json.dumps(d, default=str)
