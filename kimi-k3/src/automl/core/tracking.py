"""Experiment tracking via MLflow.

Wraps MLflow so the rest of the framework never calls MLflow directly —
tracking can be disabled via config without code changes. Logs:
- params: full config dump + per-model hyperparameters
- metrics: per-model CV/validation metrics + best-model test metrics
- artifacts: plots, reports, config snapshot
- model: the fitted best model (mlflow.sklearn)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from automl.core.config import AutoMLConfig
from automl.core.logging import get_logger

logger = get_logger()


class ExperimentTracker:
    def __init__(self, cfg: AutoMLConfig):
        self.enabled = cfg.tracking.enabled
        self._mlflow = None
        self._run = None
        if not self.enabled:
            return
        import mlflow
        self._mlflow = mlflow
        uri = cfg.tracking.tracking_uri
        # local relative sqlite path: ensure parent dir exists
        if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
            from automl.core.utils import ensure_dir
            ensure_dir(Path(uri.replace("sqlite:///", "")).parent)
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg.tracking.experiment_name)

    def __enter__(self) -> "ExperimentTracker":
        if self.enabled:
            self._run = self._mlflow.start_run()
            logger.info(f"MLflow run started: {self._run.info.run_id}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled and self._run is not None:
            self._mlflow.end_run()

    @property
    def run_id(self) -> Optional[str]:
        return self._run.info.run_id if self._run else None

    # ---- logging helpers (no-ops when disabled) ----
    def log_params(self, params: dict[str, Any], prefix: str = "") -> None:
        if not self.enabled:
            return
        flat = self._flatten(params, prefix)
        # MLflow param values are capped at 500 chars
        flat = {k: str(v)[:500] for k, v in flat.items()}
        for chunk in self._chunks(flat, 100):
            self._mlflow.log_params(chunk)

    def log_metrics(self, metrics: dict[str, float], prefix: str = "") -> None:
        if not self.enabled:
            return
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and v == v:  # skip NaN
                self._mlflow.log_metric(f"{prefix}{k}" if prefix else k, float(v))

    def log_artifact(self, path: str | Path) -> None:
        if self.enabled and Path(path).exists():
            self._mlflow.log_artifact(str(path))

    def log_artifacts(self, paths: list[str]) -> None:
        for p in paths:
            self.log_artifact(p)

    def log_model(self, model, artifact_path: str = "model") -> None:
        """Log the fitted model using the library-specific MLflow flavor,
        falling back to sklearn then skipping gracefully."""
        if not self.enabled:
            return
        module = type(model).__module__.split(".")[0]
        flavor = {"lightgbm": "lightgbm", "xgboost": "xgboost",
                  "catboost": "catboost"}.get(module, "sklearn")
        try:
            flavor_mod = getattr(self._mlflow, flavor, None) or self._mlflow.sklearn
            flavor_mod.log_model(model, name=artifact_path)
        except TypeError:  # older MLflow uses artifact_path
            try:
                flavor_mod = getattr(self._mlflow, flavor, None) or self._mlflow.sklearn
                flavor_mod.log_model(model, artifact_path)
            except Exception as e:
                logger.warning(f"MLflow model logging failed (non-fatal): {e}")
        except Exception as e:
            logger.warning(f"MLflow model logging failed (non-fatal): {e}")

    def log_config(self, cfg: AutoMLConfig) -> None:
        self.log_params(cfg.model_dump())
        if self.enabled:
            self._mlflow.log_dict(cfg.model_dump(), "config.json")

    # ---- utilities ----
    @staticmethod
    def _flatten(d: dict, prefix: str = "") -> dict:
        out = {}
        for k, v in d.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                out.update(ExperimentTracker._flatten(v, key))
            else:
                out[key] = v
        return out

    @staticmethod
    def _chunks(d: dict, n: int):
        items = list(d.items())
        for i in range(0, len(items), n):
            yield dict(items[i:i + n])
