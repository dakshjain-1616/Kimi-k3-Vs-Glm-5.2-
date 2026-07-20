"""API endpoint tests using FastAPI TestClient."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from automl.api.server import create_app
from automl.core.pipeline import run_pipeline


@pytest.fixture()
def client(clf_config, tmp_path):
    ctx = run_pipeline(clf_config)
    with TestClient(create_app(model_path=ctx.model_path)) as c:
        c.test_df = pd.read_csv(clf_config.data.path)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metadata(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    body = r.json()
    assert body["task"] == "classification"
    assert "feature_metadata" in body


def test_predict(client):
    rec = client.test_df.drop(columns=["target"]).head(3).to_dict("records")
    r = client.post("/predict", json={"records": rec})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 3
    assert len(body["probabilities"]) == 3
    assert all(0.0 <= p <= 1.0 for p in body["probabilities"])


def test_predict_bad_schema_returns_422(client):
    r = client.post("/predict", json={"records": [{"nope": 1}]})
    assert r.status_code == 422


def test_predict_empty_returns_422(client):
    r = client.post("/predict", json={"records": []})
    assert r.status_code == 422
