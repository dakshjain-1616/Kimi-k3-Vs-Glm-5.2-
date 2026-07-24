# Serving API Documentation

The FastAPI app lives in `src/mlforge/serving/app.py`. It loads a model
bundle (path from the `MLFORGE_BUNDLE` environment variable, set automatically
by `mlforge serve`) lazily on first request.

Start it:

```bash
mlforge serve --config configs/titanic.yaml --port 8000
# or directly:
MLFORGE_BUNDLE=models/titanic/<run_id> uvicorn mlforge.serving.app:app --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

## Endpoints

### `GET /health`

Liveness check.

```json
{"status": "ok", "model_loaded": true}
```

### `GET /model-info`

Metadata about the loaded bundle: experiment name, best model, task type,
test metrics, and the expected input feature schema (names + dtypes) from
`feature_metadata.json`.

### `POST /predict`

Request body — a list of feature records (missing values allowed where the
pipeline imputes them):

```json
{
  "records": [
    {"pclass": 1, "sex": "female", "age": 29, "sibsp": 0, "parch": 0,
     "fare": 100.0, "embarked": "C", "class": "First", "who": "woman",
     "adult_male": false, "deck": "B", "embark_town": "Cherbourg",
     "alone": true}
  ]
}
```

Response:

```json
{
  "predictions": [1],
  "probabilities": [0.991],
  "model_name": "xgboost",
  "n_records": 1
}
```

- Classification: `probabilities` = positive-class probability (binary).
- Regression: `probabilities` is `null`; `predictions` are continuous values.
- Malformed records → HTTP 422 (schema validation) or 400 with error detail.

## Verified behavior

Live test (see `scripts/serve_test.sh`, `reports/VERIFICATION.md`): two
different passenger payloads returned HTTP 200 with different predictions
([1, 0], probabilities [0.991, 0.200]) — confirming input-dependent inference.
