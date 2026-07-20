"""Unit tests for the configuration system."""

import numpy as np
import pytest

from automl.core.config import AutoMLConfig
from automl.core.exceptions import ConfigError
from automl.core.utils import set_global_seed


def test_default_config_loads():
    cfg = AutoMLConfig.from_yaml("configs/default.yaml")
    assert cfg.random_seed == 42
    assert cfg.tuning.strategy == "bayesian"
    assert cfg.feature_engineering.handle_missing is True


def test_example_configs_load():
    for name in ["titanic", "house_prices", "adult_income", "churn", "credit_default"]:
        cfg = AutoMLConfig.from_yaml(f"configs/{name}.yaml")
        assert cfg.data.path.endswith(".csv")


def test_missing_config_raises():
    with pytest.raises(ConfigError):
        AutoMLConfig.from_yaml("does_not_exist.yaml")


def test_invalid_config_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("random_seed: -5\ndata: {path: x.csv}\n")
    with pytest.raises(ConfigError):
        AutoMLConfig.from_yaml(bad)


def test_global_seed_deterministic():
    set_global_seed(7)
    a = np.random.rand(5)
    set_global_seed(7)
    b = np.random.rand(5)
    assert (a == b).all()


def test_config_roundtrip(tmp_path):
    cfg = AutoMLConfig.from_yaml("configs/titanic.yaml")
    out = tmp_path / "rt.yaml"
    cfg.to_yaml(out)
    cfg2 = AutoMLConfig.from_yaml(out)
    assert cfg2 == cfg
