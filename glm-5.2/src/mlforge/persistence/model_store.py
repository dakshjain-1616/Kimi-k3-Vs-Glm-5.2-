"""Model store for mlforge — save/load pipelines + metadata (joblib + JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib

from ..utils import ensure_dir, get_logger
from .metadata import ModelMetadata

logger = get_logger("persistence.model_store")

PathLike = Union[str, Path]


class ModelStore:
    """Persist and load trained pipelines with JSON metadata.

    Layout under *model_dir*::

        models/
        ├── <model_id>/
        │   ├── pipeline.joblib      # full sklearn Pipeline (preprocessor + model)
        │   └── metadata.json        # ModelMetadata as JSON
    """

    def __init__(self, model_dir: PathLike = "models"):
        self.model_dir = Path(model_dir)
        ensure_dir(self.model_dir)

    # ------------------------------------------------------------------
    def save(
        self,
        pipeline,
        metadata: ModelMetadata,
        model_id: Optional[str] = None,
    ) -> Tuple[Path, Path, str]:
        """Save *pipeline* (joblib) and *metadata* (JSON).

        Returns ``(pipeline_path, metadata_path, model_id)``.
        """
        if model_id is None:
            model_id = metadata.generate_model_id()
        metadata.model_id = model_id

        run_dir = self.model_dir / model_id
        ensure_dir(run_dir)

        pipeline_path = run_dir / "pipeline.joblib"
        metadata_path = run_dir / "metadata.json"

        joblib.dump(pipeline, pipeline_path)
        with open(metadata_path, "w", encoding="utf-8") as fh:
            json.dump(metadata.to_dict(), fh, indent=2, default=str)

        logger.info("Saved model '%s' to %s", model_id, run_dir)
        return pipeline_path, metadata_path, model_id

    # ------------------------------------------------------------------
    def load(self, model_id: str) -> Tuple[Any, ModelMetadata]:
        """Load a pipeline + metadata by *model_id*.

        Returns ``(pipeline, metadata)``.
        """
        run_dir = self.model_dir / model_id
        pipeline_path = run_dir / "pipeline.joblib"
        metadata_path = run_dir / "metadata.json"
        if not pipeline_path.exists():
            raise FileNotFoundError(f"No model found at {pipeline_path}")
        pipeline = joblib.load(pipeline_path)
        with open(metadata_path, "r", encoding="utf-8") as fh:
            metadata = ModelMetadata.from_dict(json.load(fh))
        logger.info("Loaded model '%s' from %s", model_id, run_dir)
        return pipeline, metadata

    def load_pipeline(self, model_id: str):
        """Load only the pipeline object."""
        return self.load(model_id)[0]

    def load_metadata(self, model_id: str) -> ModelMetadata:
        """Load only the metadata."""
        return self.load(model_id)[1]

    # ------------------------------------------------------------------
    def list_models(self) -> List[Dict[str, Any]]:
        """List all saved models with their metadata summary."""
        models: List[Dict[str, Any]] = []
        if not self.model_dir.exists():
            return models
        for child in sorted(self.model_dir.iterdir()):
            if not child.is_dir():
                continue
            meta_path = child / "metadata.json"
            if not meta_path.exists():
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                models.append({
                    "model_id": data.get("model_id", child.name),
                    "model_name": data.get("model_name", child.name),
                    "task_type": data.get("task_type", "unknown"),
                    "metrics": data.get("metrics", {}),
                    "timestamp": data.get("timestamp", ""),
                    "version": data.get("version", ""),
                })
            except Exception as exc:
                logger.warning("Could not read metadata for %s: %s", child.name, exc)
        return models

    def get_latest(self, model_name: Optional[str] = None) -> Optional[str]:
        """Return the model_id of the most recently saved model.

        If *model_name* is given, filter to that model name.
        """
        models = self.list_models()
        if not models:
            return None
        if model_name is not None:
            models = [m for m in models if m["model_name"] == model_name]
        if not models:
            return None
        models.sort(key=lambda m: m.get("timestamp", ""), reverse=True)
        return models[0]["model_id"]

    def delete(self, model_id: str) -> None:
        """Delete a saved model directory."""
        run_dir = self.model_dir / model_id
        if run_dir.exists():
            import shutil

            shutil.rmtree(run_dir)
            logger.info("Deleted model '%s'", model_id)


__all__ = ["ModelStore"]
