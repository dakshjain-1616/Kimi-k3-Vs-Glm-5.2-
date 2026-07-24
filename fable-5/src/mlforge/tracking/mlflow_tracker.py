"""MLflowTracker: logs params, metrics, artifacts and models to local mlruns/.

Local file-based tracking — no server required. Each ``mlforge train`` run
becomes one MLflow run containing the config snapshot, the leaderboard,
per-model CV scores, best-model test metrics and all report artifacts.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional

# MLflow >= 3.14 gates the local filesystem backend behind this flag.
# MLForge intentionally uses file-based tracking so the template stays
# self-contained (no DB server needed).
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow

from mlforge.core.config import MLForgeConfig
from mlforge.core.logging import get_logger

logger = get_logger("tracking.mlflow")


class MLflowTracker:
    """Thin, opt-out wrapper around MLflow local file tracking."""

    def __init__(self, config: MLForgeConfig, project_root: str | Path = ".") -> None:
        self.enabled = config.tracking.enabled
        self.config = config
        if not self.enabled:
            self.run_id: Optional[str] = None
            return
        uri = Path(project_root) / config.tracking.tracking_uri
        uri.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"file://{uri.resolve()}")
        mlflow.set_experiment(config.tracking.experiment_name)
        self.run_id = None

    # ------------------------------------------------------------------
    def __enter__(self) -> "MLflowTracker":
        if self.enabled:
            self._run = mlflow.start_run(run_name=self.config.experiment_name)
            self.run_id = self._run.info.run_id
            logger.info("MLflow run started: %s", self.run_id)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled:
            mlflow.end_run("FAILED" if exc_type else "FINISHED")
            logger.info("MLflow run ended: %s", self.run_id)

    # ------------------------------------------------------------------
    def log_config(self) -> None:
        if not self.enabled:
            return
        params = {
            "seed": self.config.seed,
            "dataset": self.config.dataset.name,
            "target": self.config.dataset.target,
            "task_type": self.config.dataset.task_type,
            "test_size": self.config.split.test_size,
            "val_size": self.config.split.val_size,
            "hpo_n_trials": self.config.hpo.n_trials,
            "hpo_cv_folds": self.config.hpo.cv_folds,
            "scaling": self.config.features.scaling,
            "outlier_clipping": self.config.features.outlier_clipping,
        }
        mlflow.log_params(params)
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "config_snapshot.yaml"
            import yaml

            snap.write_text(yaml.safe_dump(self.config.model_dump(), sort_keys=False))
            mlflow.log_artifact(str(snap))

    # ------------------------------------------------------------------
    def log_leaderboard(self, leaderboard, scoring: str) -> None:
        if not self.enabled:
            return
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "leaderboard.csv"
            leaderboard.to_csv(path, index=False)
            mlflow.log_artifact(str(path))
        col = f"cv_{scoring}"
        for _, row in leaderboard.iterrows():
            mlflow.log_metric(f"cv_{scoring}_{row['model']}", float(row[col]))

    # ------------------------------------------------------------------
    def log_metrics(self, metrics: dict[str, Any], prefix: str = "test") -> None:
        if not self.enabled:
            return
        flat = {
            f"{prefix}_{k}": float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        mlflow.log_metrics(flat)

    # ------------------------------------------------------------------
    def log_params(self, params: dict[str, Any], prefix: str = "best") -> None:
        if not self.enabled:
            return
        mlflow.log_params({f"{prefix}_{k}": v for k, v in params.items()})

    # ------------------------------------------------------------------
    def log_artifact_dir(self, path: str | Path, artifact_path: str | None = None) -> None:
        if not self.enabled:
            return
        p = Path(path)
        if p.is_dir():
            mlflow.log_artifacts(str(p), artifact_path=artifact_path)
        elif p.exists():
            mlflow.log_artifact(str(p), artifact_path=artifact_path)

    # ------------------------------------------------------------------
    def log_model(self, pipeline, name: str = "model") -> None:
        if not self.enabled:
            return
        try:
            # MLflow >= 3.14 defaults to skops serialization which rejects
            # custom transformer classes; cloudpickle handles them fine.
            mlflow.sklearn.log_model(
                pipeline,
                name=name,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
        except TypeError:
            try:
                mlflow.sklearn.log_model(pipeline, name=name)
            except Exception as exc:  # pragma: no cover - mlflow API drift
                logger.warning("mlflow.sklearn.log_model failed: %s", exc)
        except Exception as exc:  # pragma: no cover - mlflow API drift
            logger.warning("mlflow.sklearn.log_model failed: %s", exc)

    def set_tags(self, tags: dict[str, str]) -> None:
        if not self.enabled:
            return
        mlflow.set_tags(tags)
