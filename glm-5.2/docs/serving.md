# Serving Guide

MLForge provides a FastAPI-based inference server for deploying trained models.

## Starting the Server

### Via CLI

```bash
mlforge serve --model-dir models/titanic --port 8000
```

### Via Python

```python
import uvicorn
from mlforge.serving.app import app

uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Via Docker

```bash
docker-compose -f docker/docker-compose.yml up
```

## API Endpoints

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "models_loaded": 3
}
```

### GET /models

List all available saved models.

**Response:**
```json
{
  "models": [
    {
      "model_id": "random_forest_20240101_120000",
      "model_name": "random_forest",
      "task_type": "classification",
      "metrics": {"accuracy": 0.85, "f1": 0.82},
      "timestamp": "2024-01-01T12:00:00"
    }
  ],
  "count": 1
}
```

### GET /models/{model_id}

Get detailed info for a specific model.

**Response:**
```json
{
  "model_id": "random_forest_20240101_120000",
  "model_name": "random_forest",
  "task_type": "classification",
  "metrics": {"accuracy": 0.85},
  "target": "survived",
  "feature_names": ["pclass", "sex", "age", ...]
}
```

### POST /predict

Make a single or batch prediction.

**Request (single):**
```json
{
  "model_id": "random_forest_20240101_120000",
  "features": {
    "pclass": 3,
    "sex": "male",
    "age": 22.0,
    "fare": 7.25
  }
}
```

**Request (batch):**
```json
{
  "features": [
    {"pclass": 3, "sex": "male", "age": 22.0, "fare": 7.25},
    {"pclass": 1, "sex": "female", "age": 35.0, "fare": 53.1}
  ]
}
```

**Response:**
```json
{
  "model_id": "random_forest_20240101_120000",
  "task_type": "classification",
  "predictions": [0],
  "probabilities": [[0.95, 0.05]],
  "feature_names": ["pclass", "sex", "age", ...]
}
```

### POST /predict/batch

Alias for `/predict` with a list of records.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFORGE_MODEL_DIR` | models | Directory containing saved models |
| `MLFORGE_MODEL_ID` | (latest) | Specific model ID to load at startup |

## Error Handling

| Status Code | Description |
|-------------|-------------|
| 200 | Success |
| 404 | Model not found |
| 422 | Invalid input (missing features, wrong format) |
| 500 | Internal server error |

## CORS

CORS is enabled for all origins (`*`). For production, restrict to your domain:

```python
from mlforge.serving.app import app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_methods=["GET", "POST"],
)
```

## Production Deployment

### With Uvicorn workers

```bash
uvicorn mlforge.serving.app:app --host 0.0.0.0 --port 8000 --workers 4
```

### With Gunicorn

```bash
gunicorn mlforge.serving.app:app -w 4 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000
```

### With Docker

```bash
docker build -t mlforge -f docker/Dockerfile .
docker run -p 8000:8000 -v $(pwd)/models:/app/models mlforge
```
