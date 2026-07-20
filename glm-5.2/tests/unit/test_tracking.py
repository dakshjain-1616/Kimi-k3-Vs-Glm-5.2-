"""Unit tests for MLflow tracking."""

import os
import tempfile
from pathlib import Path

import pytest

from mlforge.tracking.mlflow_tracker import MLflowTracker
from mlforge.config import TrackingConfig


class TestMLflowTracker:
    def test_log_run(self, tmp_path):
        cfg = TrackingConfig(
            enabled=True,
            tracking_uri=f"file://{tmp_path}",
            experiment_name="test_experiment",
        )
        tracker = MLflowTracker(config=cfg)
        tracker.start_run("test_run")
        tracker.log_params({"n_estimators": 10, "max_depth": 5})
        tracker.log_metrics({"accuracy": 0.85, "f1": 0.80})
        tracker.end_run()

    def test_log_artifact(self, tmp_path):
        artifact_file = tmp_path / "test_artifact.txt"
        artifact_file.write_text("test content")

        cfg = TrackingConfig(
            enabled=True,
            tracking_uri=f"file://{tmp_path}/mlruns",
            experiment_name="test_artifact_exp",
        )
        tracker = MLflowTracker(config=cfg)
        tracker.start_run("artifact_run")
        tracker.log_artifact(str(artifact_file))
        tracker.end_run()

    def test_disabled_tracking(self, tmp_path):
        """Tracker should be a no-op when disabled."""
        cfg = TrackingConfig(
            enabled=False,
            tracking_uri=f"file://{tmp_path}",
            experiment_name="disabled_exp",
        )
        tracker = MLflowTracker(config=cfg)
        # These should not raise even when disabled
        tracker.start_run("noop")
        tracker.log_params({"a": 1})
        tracker.log_metrics({"b": 2})
        tracker.end_run()
