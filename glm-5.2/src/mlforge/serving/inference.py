"""Inference service for mlforge — loads models and serves predictions."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..persistence.model_store import ModelStore
from ..persistence.metadata import ModelMetadata
from ..utils import get_logger

logger = get_logger("serving.inference")


class InferenceService:
    """Load and serve predictions from persisted mlforge models.

    Parameters
    ----------
    model_dir : str
        Directory containing saved model artifacts.
    model_id : str, optional
        Specific model ID to load. If None, loads the latest model.
    """

    def __init__(self, model_dir: str = "models", model_id: Optional[str] = None):
        self.model_dir = model_dir
        self.store = ModelStore(model_dir=model_dir)
        self._cache: Dict[str, Tuple[Any, ModelMetadata]] = {}
        self._default_model_id: Optional[str] = model_id

    # ------------------------------------------------------------------
    def load_model(self, model_id: Optional[str] = None) -> Tuple[Any, ModelMetadata]:
        """Load a model by ID (cached). If *model_id* is None, use the latest."""
        if model_id is None:
            model_id = self._default_model_id or self.store.get_latest()
        if model_id is None:
            raise FileNotFoundError(f"No models found in {self.model_dir}")
        if model_id not in self._cache:
            logger.info("Loading model '%s' from %s", model_id, self.model_dir)
            pipeline, metadata = self.store.load(model_id)
            self._cache[model_id] = (pipeline, metadata)
        return self._cache[model_id]

    # ------------------------------------------------------------------
    def list_models(self) -> List[Dict[str, Any]]:
        """List all available models."""
        return self.store.list_models()

    def get_model_info(self, model_id: str) -> Dict[str, Any]:
        """Get metadata for a specific model."""
        _, metadata = self.load_model(model_id)
        return {
            "model_id": metadata.model_id,
            "model_name": metadata.model_name,
            "task_type": metadata.task_type,
            "metrics": metadata.metrics,
            "timestamp": metadata.timestamp,
            "target": metadata.target,
            "feature_names": metadata.feature_names,
        }

    # ------------------------------------------------------------------
    def predict(
        self,
        features: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame],
        model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Make a prediction.

        Parameters
        ----------
        features : dict, list of dicts, or DataFrame
            Input features for prediction.
        model_id : str, optional
            Model ID to use. Defaults to the latest model.

        Returns
        -------
        dict
            Dictionary with predictions, probabilities, model_id, task_type.
        """
        pipeline, metadata = self.load_model(model_id)

        # Convert input to DataFrame.
        if isinstance(features, dict):
            df = pd.DataFrame([features])
        elif isinstance(features, list):
            df = pd.DataFrame(features)
        elif isinstance(features, pd.DataFrame):
            df = features.copy()
        else:
            raise ValueError("features must be a dict, list of dicts, or DataFrame")

        # Drop target column if present.
        if metadata.target and metadata.target in df.columns:
            df = df.drop(columns=[metadata.target])

        # Ensure all expected columns are present (fill missing with NaN).
        # We can't easily know original columns, so just predict with what we have.
        predictions = pipeline.predict(df)
        result: Dict[str, Any] = {
            "model_id": metadata.model_id or "",
            "task_type": metadata.task_type,
            "predictions": np.asarray(predictions).tolist(),
        }

        # Probabilities for classification.
        if metadata.task_type == "classification":
            try:
                proba = pipeline.predict_proba(df)
                result["probabilities"] = np.asarray(proba).tolist()
            except Exception:
                pass

        result["feature_names"] = metadata.feature_names
        return result

    # ------------------------------------------------------------------
    def preload(self) -> None:
        """Preload the default model into cache at startup."""
        try:
            self.load_model(self._default_model_id)
            logger.info("Preloaded default model")
        except Exception as exc:
            logger.warning("Could not preload model: %s", exc)


__all__ = ["InferenceService"]
