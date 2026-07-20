"""Integration test: full pipeline on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from mlforge.config import from_dict
from mlforge.pipeline import MLForgePipeline


class TestPipelineClassification:
    def test_full_classification_pipeline(self, classification_data, tmp_path):
        cfg = from_dict({
            "seed": 42,
            "data": {"target": "target", "task": "classification", "test_size": 0.2},
            "models": {"models": ["random_forest"]},
            "tuning": {"enabled": False},
            "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
            "tracking": {"enabled": False},
            "explainability": {"enabled": False},
            "persistence": {"enabled": True, "model_dir": str(tmp_path / "models")},
            "pipeline": {
                "validate": False, "eda": False, "clean": True, "engineer": True,
                "split": True, "tune": False, "evaluate": True, "explain": False,
                "persist": True, "track": False,
            },
        })
        pipe = MLForgePipeline(cfg)
        report = pipe.run(df=classification_data)

        assert report is not None
        assert len(report.model_results) == 1
        result = report.model_results[0]
        assert result.model_name == "random_forest"
        assert result.test_metrics.get("accuracy", 0) > 0.5
        assert result.model_id is not None

    def test_pipeline_with_tuning(self, classification_data, tmp_path):
        cfg = from_dict({
            "seed": 42,
            "data": {"target": "target", "task": "classification", "test_size": 0.25},
            "models": {"models": ["random_forest"]},
            "tuning": {"enabled": True, "n_trials": 3, "cv_folds": 3},
            "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
            "tracking": {"enabled": False},
            "explainability": {"enabled": False},
            "persistence": {"enabled": False},
            "pipeline": {
                "validate": False, "eda": False, "clean": True, "engineer": True,
                "split": True, "tune": True, "evaluate": True, "explain": False,
                "persist": False, "track": False,
            },
        })
        pipe = MLForgePipeline(cfg)
        report = pipe.run(df=classification_data)
        assert len(report.model_results) == 1
        assert report.model_results[0].best_params is not None


class TestPipelineRegression:
    def test_full_regression_pipeline(self, regression_data, tmp_path):
        cfg = from_dict({
            "seed": 42,
            "data": {"target": "target", "task": "regression", "test_size": 0.2},
            "models": {"models": ["random_forest"]},
            "tuning": {"enabled": False},
            "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
            "tracking": {"enabled": False},
            "explainability": {"enabled": False},
            "persistence": {"enabled": True, "model_dir": str(tmp_path / "models")},
            "pipeline": {
                "validate": False, "eda": False, "clean": True, "engineer": True,
                "split": True, "tune": False, "evaluate": True, "explain": False,
                "persist": True, "track": False,
            },
        })
        pipe = MLForgePipeline(cfg)
        report = pipe.run(df=regression_data)

        assert len(report.model_results) == 1
        result = report.model_results[0]
        assert result.test_metrics.get("r2") is not None
        assert result.test_metrics["r2"] > 0.5  # Should be high for linear data


class TestPipelineMultiModel:
    def test_multiple_models(self, classification_data, tmp_path):
        cfg = from_dict({
            "seed": 42,
            "data": {"target": "target", "task": "classification", "test_size": 0.2},
            "models": {"models": ["random_forest", "logistic_regression"]},
            "tuning": {"enabled": False},
            "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
            "tracking": {"enabled": False},
            "explainability": {"enabled": False},
            "persistence": {"enabled": False},
            "pipeline": {
                "validate": False, "eda": False, "clean": True, "engineer": True,
                "split": True, "tune": False, "evaluate": True, "explain": False,
                "persist": False, "track": False,
            },
        })
        pipe = MLForgePipeline(cfg)
        report = pipe.run(df=classification_data)
        assert len(report.model_results) == 2
        model_names = {r.model_name for r in report.model_results}
        assert "random_forest" in model_names
        assert "logistic_regression" in model_names
