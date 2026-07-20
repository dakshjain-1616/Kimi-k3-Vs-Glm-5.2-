"""FastAPI application for mlforge model serving.

Endpoints:
    GET  /health          — health check
    GET  /models          — list available models
    GET  /models/{id}     — get model info
    POST /predict         — single or batch prediction
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
)
from .inference import InferenceService

app = FastAPI(
    title="MLForge Serving API",
    description="Production-ready ML model serving with mlforge.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Service initialization (reads env vars set by CLI or defaults)
# ---------------------------------------------------------------------------

_model_dir = os.environ.get("MLFORGE_MODEL_DIR", "models")
_model_id = os.environ.get("MLFORGE_MODEL_ID", None)

# Auto-detect: if model_dir has subdirectories, try to find the latest model.
if _model_id is None:
    # Try common subdirectories.
    for subdir in ["titanic", "titanic_pipeline"]:
        candidate = Path(_model_dir) / subdir
        if candidate.exists():
            _model_dir = str(candidate)
            break

service = InferenceService(model_dir=_model_dir, model_id=_model_id)


@app.on_event("startup")
def _startup():
    """Preload the default model at startup."""
    try:
        service.preload()
    except Exception:
        pass  # Non-fatal — endpoints will return 404 if no model loaded.


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health():
    """Health check endpoint."""
    models = service.list_models()
    return HealthResponse(status="ok", version="0.1.0", models_loaded=len(models))


@app.get("/models", response_model=ModelsResponse)
def list_models():
    """List all available saved models."""
    models = service.list_models()
    model_infos = [
        ModelInfo(
            model_id=m["model_id"],
            model_name=m["model_name"],
            task_type=m["task_type"],
            metrics=m.get("metrics", {}),
            timestamp=m.get("timestamp", ""),
        )
        for m in models
    ]
    return ModelsResponse(models=model_infos, count=len(model_infos))


@app.get("/models/{model_id}", response_model=ModelInfo)
def get_model(model_id: str):
    """Get detailed info for a specific model."""
    try:
        info = service.get_model_info(model_id)
        return ModelInfo(**info)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a single or batch prediction.

    The ``features`` field accepts either a single record (dict) or a list
    of records (list of dicts). If ``model_id`` is omitted, the latest
    model is used.
    """
    try:
        result = service.predict(request.features, model_id=request.model_id)
        return PredictionResponse(
            model_id=result["model_id"],
            task_type=result["task_type"],
            predictions=result["predictions"],
            probabilities=result.get("probabilities"),
            feature_names=result.get("feature_names"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch", response_model=PredictionResponse)
def predict_batch(request: PredictionRequest):
    """Batch prediction (alias for /predict with a list of records)."""
    if not isinstance(request.features, list):
        raise HTTPException(status_code=422, detail="Batch prediction requires a list of feature dicts.")
    return predict(request)


__all__ = ["app"]
