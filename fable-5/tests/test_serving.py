"""FastAPI serving tests via TestClient against a freshly trained bundle."""


import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def served_client(clf_config, synthetic_classification_df, monkeypatch):
    """Train a tiny model, point the app at its bundle, return a TestClient."""
    from mlforge.pipeline import run_training

    summary = run_training(clf_config, run_eda=False, run_explain=False)
    monkeypatch.setenv("MLFORGE_BUNDLE", summary["bundle_dir"])

    import mlforge.serving.app as serving_app

    serving_app._bundle = None  # force reload against this bundle
    yield TestClient(serving_app.app), synthetic_classification_df
    serving_app._bundle = None


def test_health_endpoint(served_client):
    client, _ = served_client
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info_endpoint(served_client):
    client, _ = served_client
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["task_type"] == "classification"
    assert "accuracy" in body["metrics"]


def test_predict_returns_varying_predictions(served_client):
    client, df = served_client
    rec_pos = {"x1": 3.0, "x2": 0.5, "cat": "a", "flag": True}
    rec_neg = {"x1": -3.0, "x2": 9.5, "cat": "b", "flag": False}
    r = client.post("/predict", json={"records": [rec_pos, rec_neg]})
    assert r.status_code == 200
    body = r.json()
    assert body["n_records"] == 2
    p0, p1 = body["probabilities"][0][1], body["probabilities"][1][1]
    assert abs(p0 - p1) > 0.1, "predictions should vary across very different inputs"


def test_predict_empty_records_rejected(served_client):
    client, _ = served_client
    r = client.post("/predict", json={"records": []})
    assert r.status_code == 422  # pydantic min_length validation
