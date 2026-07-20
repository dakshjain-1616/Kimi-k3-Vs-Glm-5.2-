"""Inference: load a saved bundle and predict on raw data.

The Predictor validates incoming raw rows against the persisted
FeatureMetadata (missing/extra columns are reported; known columns are
reordered/cast), then applies the fitted preprocessor and model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from automl.core.constants import TASK_CLASSIFICATION
from automl.core.exceptions import InferenceError
from automl.detection.dataset_detector import FeatureMetadata
from automl.persistence.registry import load_model_bundle


class Predictor:
    def __init__(self, bundle: dict[str, Any]):
        self.model = bundle["model"]
        self.preprocessor = bundle["preprocessor"]
        self.metadata = FeatureMetadata(**bundle["feature_metadata"])
        self.metrics = bundle.get("metrics", {})
        self.name = bundle.get("name", "model")
        self.task = self.metadata.task

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        p = Path(path)
        if not p.exists():
            raise InferenceError(f"Model bundle not found: {p}")
        return cls(load_model_bundle(p))

    def _validate_and_prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        expected = set(self.metadata.feature_columns) | set(self.metadata.id_columns)
        missing = [c for c in self.metadata.feature_columns if c not in df.columns]
        if missing:
            raise InferenceError(f"Input is missing required columns: {missing}")
        # keep only columns the preprocessor knows, in training order;
        # id columns are passed through (preprocessor drops them via 'drop')
        keep = [c for c in df.columns if c in expected]
        return df[keep].copy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._validate_and_prepare(df)
        return self.model.predict(self.preprocessor.transform(X))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.task != TASK_CLASSIFICATION or not hasattr(self.model, "predict_proba"):
            raise InferenceError("Model does not support probability prediction")
        X = self._validate_and_prepare(df)
        return self.model.predict_proba(self.preprocessor.transform(X))

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predictions (+ probabilities for binary classification) as a DataFrame."""
        result = pd.DataFrame(index=df.index)
        result["prediction"] = self.predict(df)
        if self.task == TASK_CLASSIFICATION and hasattr(self.model, "predict_proba"):
            proba = self.predict_proba(df)
            if proba.ndim == 2 and proba.shape[1] == 2:
                result["probability"] = proba[:, 1]
        return result
