"""FastAPI inference server for a saved MLForge model bundle.

The bundle directory is chosen by the ``MLFORGE_BUNDLE`` environment
variable (set automatically by ``mlforge serve``). Endpoints:

- ``GET  /health``      — liveness + bundle status
- ``GET  /model-info``  — metadata: task type, metrics, input schema
- ``POST /predict``     — score JSON records, returns predictions
  (+ per-class probabilities for classification)
"""

from __future__ import annotations

import os
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mlforge.core.logging import get_logger

logger = get_logger("serving.app")

app = FastAPI(
    title="MLForge Inference Server",
    description="Serves the best model trained by `mlforge train`.",
    version="0.1.0",
)

_bundle = None


def _get_bundle():
    """Lazy-load the bundle so importing the app never fails."""
    global _bundle
    if _bundle is None:
        path = os.environ.get("MLFORGE_BUNDLE")
        if not path:
            raise HTTPException(
                status_code=503,
                detail="No model bundle configured. Set MLFORGE_BUNDLE or use `mlforge serve`.",
            )
        from mlforge.registry import load_bundle

        try:
            _bundle = load_bundle(path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.info("Serving bundle: %s", path)
    return _bundle


# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    """One or more feature records to score."""

    records: list[dict[str, Any]] = Field(
        ..., min_length=1, description="List of feature dicts (column -> value)."
    )


class PredictResponse(BaseModel):
    predictions: list[Any]
    probabilities: Optional[list[list[float]]] = None
    model_name: str
    n_records: int


# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    loaded = _bundle is not None
    configured = bool(os.environ.get("MLFORGE_BUNDLE"))
    return {"status": "ok", "bundle_configured": configured, "bundle_loaded": loaded}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    b = _get_bundle()
    return {
        "task_type": b.task_type,
        "best_model": b.training_stats.get("best_model"),
        "metrics": {k: v for k, v in b.metrics.items() if not isinstance(v, list)},
        "input_columns": b.input_columns,
        "target": b.feature_metadata.get("target"),
        "bundle_path": str(b.path),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    b = _get_bundle()
    try:
        preds = b.predict(req.records)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}") from exc

    probabilities = None
    if b.task_type == "classification":
        try:
            probabilities = b.predict_proba(req.records).tolist()
        except Exception:  # model without predict_proba
            probabilities = None

    return PredictResponse(
        predictions=[p.item() if hasattr(p, "item") else p for p in preds],
        probabilities=probabilities,
        model_name=str(b.training_stats.get("best_model", "model")),
        n_records=len(req.records),
    )
