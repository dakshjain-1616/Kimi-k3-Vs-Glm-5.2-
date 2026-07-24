"""Model bundle persistence.

A bundle directory ``models/<experiment>/<run_id>/`` contains:
- ``model.joblib``       — the full fitted pipeline (preprocessing + model)
- ``metrics.json``       — best-model test metrics
- ``config.yaml``        — config snapshot used for training
- ``feature_metadata.json`` — input schema, transformed feature names, task type
- ``training_stats.json``   — split sizes, scoring, seed, leaderboard
- ``MANIFEST.json``      — bundle manifest (versions, timestamps)

``models/<experiment>/latest`` is a text pointer to the newest run directory
(symlink-free for portability).
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd
import yaml

from mlforge.core.config import MLForgeConfig
from mlforge.core.logging import get_logger

logger = get_logger("registry.bundle")

LATEST_POINTER = "latest"


@dataclass
class ModelBundle:
    """A loaded model bundle ready for inference."""

    pipeline: Any
    metrics: dict[str, Any]
    config: dict[str, Any]
    feature_metadata: dict[str, Any]
    training_stats: dict[str, Any]
    path: Path

    # ------------------------------------------------------------------
    @property
    def task_type(self) -> str:
        return self.feature_metadata.get("task_type", "classification")

    @property
    def input_columns(self) -> list[str]:
        return self.feature_metadata.get("input_columns", [])

    # ------------------------------------------------------------------
    def predict(self, records: pd.DataFrame | list[dict[str, Any]]):
        df = self._to_frame(records)
        return self.pipeline.predict(df)

    def predict_proba(self, records: pd.DataFrame | list[dict[str, Any]]):
        df = self._to_frame(records)
        if not hasattr(self.pipeline, "predict_proba"):
            raise ValueError("Model does not support probability predictions")
        return self.pipeline.predict_proba(df)

    def _to_frame(self, records) -> pd.DataFrame:
        df = pd.DataFrame(records) if not isinstance(records, pd.DataFrame) else records.copy()
        # add missing columns as NaN (imputers handle them); order columns
        for col in self.input_columns:
            if col not in df.columns:
                df[col] = None
        return df[self.input_columns] if self.input_columns else df


# ---------------------------------------------------------------------------


def save_bundle(
    pipeline,
    config: MLForgeConfig,
    metrics: dict[str, Any],
    feature_metadata: dict[str, Any],
    training_stats: dict[str, Any],
    leaderboard: Optional[pd.DataFrame] = None,
    run_id: Optional[str] = None,
    project_root: str | Path = ".",
) -> Path:
    """Persist a trained pipeline + metadata as a versioned bundle."""
    root = Path(project_root) / config.output.models_dir / config.experiment_name
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    bundle_dir = root / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, bundle_dir / "model.joblib")
    (bundle_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (bundle_dir / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False)
    )
    (bundle_dir / "feature_metadata.json").write_text(json.dumps(feature_metadata, indent=2))
    stats = dict(training_stats)
    if leaderboard is not None:
        leaderboard.to_csv(bundle_dir / "leaderboard.csv", index=False)
        stats["leaderboard"] = leaderboard.to_dict(orient="records")
    (bundle_dir / "training_stats.json").write_text(json.dumps(stats, indent=2, default=str))

    import sklearn

    manifest = {
        "run_id": run_id,
        "experiment": config.experiment_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "mlforge": "0.1.0",
        "files": sorted(p.name for p in bundle_dir.iterdir()),
    }
    (bundle_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    (root / LATEST_POINTER).write_text(run_id)
    logger.info("Saved model bundle to %s", bundle_dir)
    return bundle_dir


# ---------------------------------------------------------------------------


def latest_bundle_path(
    experiment_name: str, models_dir: str | Path = "models", project_root: str | Path = "."
) -> Path:
    """Resolve the newest bundle directory for an experiment."""
    root = Path(project_root) / models_dir / experiment_name
    pointer = root / LATEST_POINTER
    if pointer.exists():
        run_id = pointer.read_text().strip()
        candidate = root / run_id
        if candidate.is_dir():
            return candidate
    # fallback: newest directory by name
    dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    if not dirs:
        raise FileNotFoundError(
            f"No model bundles found under {root}. Run `mlforge train` first."
        )
    return dirs[-1]


def load_bundle(path: str | Path) -> ModelBundle:
    """Load a bundle directory produced by :func:`save_bundle`."""
    path = Path(path)
    if not (path / "model.joblib").exists():
        raise FileNotFoundError(f"Not a model bundle (missing model.joblib): {path}")
    pipeline = joblib.load(path / "model.joblib")

    def _read(name: str) -> dict[str, Any]:
        p = path / name
        return json.loads(p.read_text()) if p.exists() else {}

    config = {}
    if (path / "config.yaml").exists():
        config = yaml.safe_load((path / "config.yaml").read_text())

    bundle = ModelBundle(
        pipeline=pipeline,
        metrics=_read("metrics.json"),
        config=config,
        feature_metadata=_read("feature_metadata.json"),
        training_stats=_read("training_stats.json"),
        path=path,
    )
    logger.info("Loaded model bundle from %s", path)
    return bundle
