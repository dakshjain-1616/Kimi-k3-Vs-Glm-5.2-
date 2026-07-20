"""FastAPI inference server.

Endpoints:
- GET  /health      — liveness probe
- GET  /metadata    — model + feature schema information
- POST /predict     — predictions for a list of raw records

The model bundle path is taken from the AUTOML_MODEL_PATH environment
variable (default: models/best_model.joblib) and loaded once at startup.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from automl.core.exceptions import InferenceError
from automl.inference.predictor import Predictor

MODEL_PATH_ENV = "AUTOML_MODEL_PATH"
DEFAULT_MODEL_PATH = "models/best_model.joblib"


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1,
                                          description="Raw feature rows")


class PredictResponse(BaseModel):
    predictions: list[Any]
    probabilities: Optional[list[float]] = None
    model_name: str
    task: str


def create_app(model_path: Optional[str] = None) -> FastAPI:
    path = model_path or os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.predictor = Predictor.load(path)
        except Exception as e:
            app.state.predictor = None
            app.state.load_error = str(e)
        yield

    app = FastAPI(title="AutoML Inference Server", version="0.1.0",
                  lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        ok = getattr(app.state, "predictor", None) is not None
        return {"status": "ok" if ok else "model_not_loaded",
                "model_path": path,
                **({} if ok else {"error": getattr(app.state, "load_error", "")})}

    @app.get("/metadata")
    def metadata() -> dict:
        p: Predictor | None = getattr(app.state, "predictor", None)
        if p is None:
            raise HTTPException(503, "Model not loaded")
        return {
            "model_name": p.name,
            "task": p.task,
            "metrics": p.metrics,
            "feature_metadata": p.metadata.model_dump(),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        p: Predictor | None = getattr(app.state, "predictor", None)
        if p is None:
            raise HTTPException(503, "Model not loaded")
        df = pd.DataFrame(req.records)
        try:
            result = p.predict_frame(df)
        except InferenceError as e:
            raise HTTPException(422, str(e))
        return PredictResponse(
            predictions=result["prediction"].tolist(),
            probabilities=(result["probability"].tolist()
                           if "probability" in result.columns else None),
            model_name=p.name, task=p.task)

    return app


app = create_app()
