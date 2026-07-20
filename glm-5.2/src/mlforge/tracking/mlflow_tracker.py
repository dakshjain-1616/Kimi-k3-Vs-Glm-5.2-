"""MLflow tracking for mlforge — logs params, metrics, artifacts, models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import mlflow

from ..config import TrackingConfig
from ..utils import get_logger

logger = get_logger("tracking.mlflow")

PathLike = Union[str, Path]


class MLflowTracker:
    """Thin wrapper around MLflow for experiment/run management.

    Parameters
    ----------
    config : TrackingConfig
        Tracking configuration (URI, experiment name, etc.).
    """

    def __init__(self, config: Optional[TrackingConfig] = None):
        self.config = config or TrackingConfig()
        self._active_run = None
        self._setup()

    def _setup(self) -> None:
        """Configure the MLflow tracking URI and experiment."""
        if not self.config.enabled:
            logger.info("MLflow tracking disabled.")
            return
        import os

        # MLflow 3.x deprecated the file store; allow it explicitly for local use.
        uri = self.config.tracking_uri
        if uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(uri)
        try:
            mlflow.set_experiment(self.config.experiment_name)
        except Exception as exc:
            logger.warning("Could not set MLflow experiment '%s': %s", self.config.experiment_name, exc)
        logger.info("MLflow tracking URI=%s, experiment=%s", uri, self.config.experiment_name)

    # ------------------------------------------------------------------
    def start_run(self, run_name: Optional[str] = None) -> "MLflowTracker":
        """Start an MLflow run (if tracking is enabled)."""
        if not self.config.enabled:
            return self
        name = run_name or self.config.run_name
        self._active_run = mlflow.start_run(run_name=name)
        logger.info("Started MLflow run: %s", name or "(auto)")
        return self

    def end_run(self) -> None:
        """End the active MLflow run."""
        if not self.config.enabled:
            return
        mlflow.end_run()
        self._active_run = None

    def __enter__(self) -> "MLflowTracker":
        return self.start_run()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.end_run()

    # ------------------------------------------------------------------
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log a dict of parameters."""
        if not self.config.enabled:
            return
        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as exc:
                logger.debug("Could not log param '%s': %s", key, exc)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        """Log a dict of metrics."""
        if not self.config.enabled:
            return
        for key, value in metrics.items():
            try:
                mlflow.log_metric(key, float(value))
            except Exception as exc:
                logger.debug("Could not log metric '%s': %s", key, exc)

    def log_artifact(self, path: PathLike, artifact_path: Optional[str] = None) -> None:
        """Log a single artifact file."""
        if not self.config.enabled:
            return
        try:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        except Exception as exc:
            logger.debug("Could not log artifact '%s': %s", path, exc)

    def log_artifacts(self, dir_path: PathLike, artifact_path: Optional[str] = None) -> None:
        """Log all files in a directory."""
        if not self.config.enabled:
            return
        try:
            mlflow.log_artifacts(str(dir_path), artifact_path=artifact_path)
        except Exception as exc:
            logger.debug("Could not log artifacts from '%s': %s", dir_path, exc)

    def log_model(self, model, artifact_path: str = "model") -> None:
        """Log a model (sklearn-compatible) to MLflow."""
        if not self.config.enabled or not self.config.log_models:
            return
        try:
            estimator = getattr(model, "estimator", model)
            mlflow.sklearn.log_model(estimator, artifact_path)
        except Exception as exc:
            logger.warning("Could not log model to MLflow: %s", exc)

    def log_feature_metadata(self, feature_info: Any) -> None:
        """Log feature engineering metadata as a JSON artifact."""
        if not self.config.enabled:
            return
        try:
            from ..utils import save_json
            import tempfile

            tmp = Path(tempfile.mkdtemp()) / "feature_info.json"
            data = feature_info
            if hasattr(feature_info, "__dict__"):
                data = vars(feature_info)
            elif hasattr(feature_info, "to_dict"):
                data = feature_info.to_dict()
            save_json(data, tmp)
            mlflow.log_artifact(str(tmp), artifact_path="metadata")
        except Exception as exc:
            logger.debug("Could not log feature metadata: %s", exc)

    # ------------------------------------------------------------------
    @property
    def active_run_id(self) -> Optional[str]:
        """Return the active run ID (or None)."""
        if not self.config.enabled:
            return None
        run = mlflow.active_run()
        return run.info.run_id if run else None


__all__ = ["MLflowTracker"]
