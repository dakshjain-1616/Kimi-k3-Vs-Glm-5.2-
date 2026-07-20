# Deployment Guide

## Overview

The framework ships a production deployment topology:

- **FastAPI inference server** (this repo's `docker/Dockerfile`)
- **MLflow tracking server** with a **PostgreSQL** backend store
- Orchestrated by `docker/docker-compose.yml`

## Local serving (no Docker)

```bash
automl serve --model models/best_model.joblib --host 0.0.0.0 --port 8000
```

The model bundle is loaded once at startup; every request reuses it.

## Docker

### Build

```bash
docker build -f docker/Dockerfile -t automl:latest .
```

### Run a single container

```bash
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models:ro \
  -e AUTOML_MODEL_PATH=/app/models/best_model.joblib \
  automl:latest
```

### Full stack with Compose

```bash
cd docker
docker compose up --build
```

Services:

| Service | Port | Purpose |
|---|---|---|
| `api` | 8000 | FastAPI inference (`/predict`, `/health`, `/metadata`) |
| `mlflow` | 5000 | Tracking UI + REST API |
| `postgres` | 5432 (internal) | MLflow backend store |

Environment variables are read from `.env` (see `.env.example`).

## Operational guidance

- **Model rollout**: the bundle is immutable after training. Deploy by mounting a new bundle and restarting — or run blue/green behind a load balancer.
- **Health checks**: `/health` is suitable for liveness/readiness probes.
- **Scaling**: the server is CPU-bound per request; scale with uvicorn workers (`--workers N`) or container replicas. Keep `N ≤ cores`.
- **Tracking**: point `MLFLOW_TRACKING_URI` at the Compose `mlflow` service (`http://mlflow:5000`) from training jobs.
- **Security**: the API has no auth by default — put it behind an API gateway / reverse proxy (TLS, authn) before exposing publicly.
- **Artifacts**: never bake datasets or secrets into the image; mount `models/` read-only.

## Verifying a deployment

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metadata
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"records": [{"pclass": 3, "sex": "male", "age": 22, "sibsp": 1,
                    "parch": 0, "fare": 7.25, "embarked": "S"}]}'
```
