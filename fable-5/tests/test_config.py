"""Unit tests: config schemas + YAML loader."""

import pytest

from mlforge.core.config import MLForgeConfig, load_config


def test_load_valid_config(tmp_path):
    p = tmp_path / "ok.yaml"
    p.write_text(
        "experiment_name: demo\n"
        "seed: 5\n"
        "dataset:\n  name: d\n  source: data.csv\n  target: y\n"
    )
    cfg = load_config(p)
    assert isinstance(cfg, MLForgeConfig)
    assert cfg.seed == 5
    assert cfg.dataset.target == "y"
    assert cfg.hpo.n_trials == 10  # default


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")


def test_invalid_config_raises_clear_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("experiment_name: demo\nseed: -3\ndataset:\n  name: d\n  source: s\n")
    with pytest.raises(ValueError, match="Invalid config"):
        load_config(p)


def test_unknown_model_key_rejected(tmp_path):
    p = tmp_path / "bad_model.yaml"
    p.write_text(
        "experiment_name: demo\n"
        "dataset:\n  name: d\n  source: s\n  target: y\n"
        "models:\n  include: [not_a_model]\n"
    )
    with pytest.raises(ValueError, match="Unknown model keys"):
        load_config(p)


def test_split_fractions_validated():
    with pytest.raises(ValueError):
        MLForgeConfig.model_validate(
            {
                "experiment_name": "x",
                "dataset": {"name": "d", "source": "s", "target": "y"},
                "split": {"test_size": 0.6, "val_size": 0.4},
            }
        )
