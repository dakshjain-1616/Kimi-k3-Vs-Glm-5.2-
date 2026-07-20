"""Pydantic schemas for the mlforge FastAPI serving layer."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Request body for a single or batch prediction."""

    model_id: Optional[str] = Field(None, description="Model ID to use. If omitted, uses the latest model.")
    features: Union[Dict[str, Any], List[Dict[str, Any]]] = Field(
        ..., description="A single record (dict) or a list of records (list of dicts)."
    )


class PredictionResponse(BaseModel):
    """Response body for a prediction."""

    model_id: str
    task_type: str
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    feature_names: Optional[List[str]] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = "0.1.0"
    models_loaded: int = 0


class ModelInfo(BaseModel):
    """Information about a single saved model."""

    model_id: str
    model_name: str
    task_type: str
    metrics: Dict[str, Any] = {}
    timestamp: str = ""
    target: Optional[str] = None
    feature_names: List[str] = []


class ModelsResponse(BaseModel):
    """Response listing all available models."""

    models: List[ModelInfo]
    count: int


__all__ = [
    "PredictionRequest",
    "PredictionResponse",
    "HealthResponse",
    "ModelInfo",
    "ModelsResponse",
]
