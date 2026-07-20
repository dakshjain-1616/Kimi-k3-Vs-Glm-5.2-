# HTTP API Reference

The inference server is a FastAPI app created by `automl.api.server:create_app()`.

## Starting the server

```bash
# via CLI (recommended) — sets AUTOML_MODEL_PATH for you
automl serve --model models/best_model.joblib --host 0.0.0.0 --port 8000

# or directly with uvicorn
AUTOML_MODEL_PATH=models/best_model.joblib \
  uvicorn "automl.api.server:create_app" --factory --port 8000
```

Interactive Swagger docs: `http://localhost:8000/docs`

## Endpoints

### `GET /health`

Liveness probe.

**Response 200**
```json
{"status": "ok", "model_loaded": true}
```

### `GET /metadata`

Training-time metadata for the loaded model.

**Response 200**
```json
{
  "task": "classification",
  "target_column": "survived",
  "model_type": "LGBMClassifier",
  "feature_metadata": {"numeric_columns": ["age", "fare"], "...": "..."},
  "metrics": {"roc_auc": 0.916}
}
```

### `POST /predict`

Batch prediction from raw records (no manual preprocessing — the bundle's
fitted preprocessor is applied server-side).

**Request**
```json
{
  "records": [
    {"pclass": 3, "sex": "male", "age": 22.0, "sibsp": 1,
     "parch": 0, "fare": 7.25, "embarked": "S"}
  ]
}
```

**Response 200**
```json
{
  "predictions": [0],
  "probabilities": [0.13],
  "n": 1
}
```

`probabilities` is present for classification models that support
`predict_proba`; omitted for regression.

**Error responses**

| Status | Cause |
|---|---|
| 422 | Empty `records`, or records missing required training columns (schema validated against training metadata) |
| 503 | Server started without a loadable model |

## Python client example

```python
import requests

resp = requests.post(
    "http://localhost:8000/predict",
    json={"records": [{"pclass": 1, "sex": "female", "age": 29,
                        "sibsp": 0, "parch": 0, "fare": 211.3,
                        "embarked": "C"}]},
    timeout=10,
)
print(resp.json()["predictions"])
```

## Notes

- The model is loaded **once at startup** and cached in app state (no per-request disk I/O).
- For horizontal scaling, run multiple uvicorn workers or replicas behind a load balancer; the bundle is read-only after load.
- See [deployment.md](deployment.md) for the Docker Compose topology (API + MLflow + PostgreSQL).
