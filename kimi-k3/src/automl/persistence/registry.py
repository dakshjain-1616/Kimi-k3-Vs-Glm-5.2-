"""Model persistence: a versioned bundle saved to models/.

The bundle contains everything needed for inference without re-running
any pipeline code:
- the fitted model
- the fitted preprocessor
- FeatureMetadata (schema used to validate raw inference input)
- metrics, best hyperparameters, training statistics, config snapshot
- timestamp and framework version

A registry.json index tracks all saved bundles and which is "best".
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from automl import __version__
from automl.core.utils import ensure_dir
from automl.detection.dataset_detector import FeatureMetadata

BUNDLE_FILE = "bundle.joblib"
INDEX_FILE = "registry.json"


def save_model_bundle(model, preprocessor, metadata: FeatureMetadata,
                      metrics: dict, best_params: dict, config_snapshot: dict,
                      training_stats: dict, models_dir: str | Path,
                      name: str = "best_model") -> Path:
    out = ensure_dir(models_dir)
    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_metadata": metadata.model_dump(),
        "metrics": metrics,
        "best_params": best_params,
        "config": config_snapshot,
        "training_stats": training_stats,
        "framework_version": __version__,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "name": name,
    }
    path = out / f"{name}.joblib"
    joblib.dump(bundle, path)

    # also persist human-readable metadata
    meta_json = {k: v for k, v in bundle.items() if k not in ("model", "preprocessor")}
    (out / f"{name}_metadata.json").write_text(json.dumps(meta_json, indent=2, default=str))

    # update index
    index_path = out / INDEX_FILE
    index = json.loads(index_path.read_text()) if index_path.exists() else {"models": {}}
    index["models"][name] = {
        "path": str(path),
        "saved_at": bundle["saved_at"],
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        "task": metadata.task,
    }
    index["best"] = name
    index_path.write_text(json.dumps(index, indent=2))
    return path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)
