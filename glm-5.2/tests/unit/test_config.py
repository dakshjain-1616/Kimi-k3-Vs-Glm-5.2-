"""Unit tests for config loading and typed dataclasses."""

import tempfile
from pathlib import Path

import pytest

from mlforge.config import (
    MLForgeConfig,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    from_dict,
    load_config,
)


class TestConfigFromDict:
    def test_minimal_config(self):
        cfg = from_dict({"seed": 42})
        assert cfg.seed == 42
        assert isinstance(cfg.data, DataConfig)
        assert isinstance(cfg.models, ModelConfig)

    def test_nested_config(self):
        cfg = from_dict({
            "seed": 123,
            "data": {"target": "y", "task": "classification", "test_size": 0.25},
            "models": {"models": ["random_forest", "lightgbm"]},
            "tuning": {"enabled": True, "n_trials": 10},
        })
        assert cfg.data.target == "y"
        assert cfg.data.task == "classification"
        assert cfg.data.test_size == 0.25
        assert cfg.models.models == ["random_forest", "lightgbm"]
        assert cfg.tuning.enabled is True
        assert cfg.tuning.n_trials == 10

    def test_defaults(self):
        cfg = from_dict({})
        assert cfg.seed == 42
        assert cfg.data.test_size == 0.2
        assert cfg.tuning.enabled is True


class TestLoadConfigYaml:
    def test_load_yaml(self):
        yaml_content = """
seed: 99
data:
  target: price
  task: regression
  test_size: 0.15
models:
  models:
    - random_forest
    - xgboost
tuning:
  enabled: false
"""
        with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            cfg = load_config(f.name)

        assert cfg.seed == 99
        assert cfg.data.target == "price"
        assert cfg.data.task == "regression"
        assert cfg.data.test_size == 0.15
        assert cfg.models.models == ["random_forest", "xgboost"]
        assert cfg.tuning.enabled is False

    def test_load_existing_classification_config(self):
        cfg = load_config("configs/classification.yaml")
        assert cfg.data.task == "classification"

    def test_load_existing_regression_config(self):
        cfg = load_config("configs/regression.yaml")
        assert cfg.data.task == "regression"
