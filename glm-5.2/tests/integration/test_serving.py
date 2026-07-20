"""Integration test: FastAPI serving endpoints."""

import pytest

from fastapi.testclient import TestClient


class TestServing:
    def test_health(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["models_loaded"] >= 1

    def test_list_models(self, api_client):
        r = api_client.get("/models")
        assert r.status_code == 200
        data = r.json()
        assert data["count"] >= 1
        assert len(data["models"]) >= 1
        assert "model_id" in data["models"][0]

    def test_predict(self, api_client):
        sample = {
            "age": 25.0,
            "income": 50000,
            "city": "NYC",
            "is_member": True,
            "score": 55.0,
        }
        r = api_client.post("/predict", json={"features": sample})
        assert r.status_code == 200
        data = r.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 1
        assert data["task_type"] == "classification"

    def test_predict_batch(self, api_client):
        samples = [
            {"age": 25.0, "income": 50000, "city": "NYC", "is_member": True, "score": 55.0},
            {"age": 40.0, "income": 80000, "city": "LA", "is_member": False, "score": 30.0},
        ]
        r = api_client.post("/predict", json={"features": samples})
        assert r.status_code == 200
        data = r.json()
        assert len(data["predictions"]) == 2

    def test_predict_invalid_model(self, api_client):
        sample = {"age": 25.0, "income": 50000, "city": "NYC", "is_member": True, "score": 55.0}
        r = api_client.post("/predict", json={"features": sample, "model_id": "nonexistent"})
        assert r.status_code == 404
