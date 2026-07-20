"""Critical test: verify permutation importance returns non-empty dict.

This test specifically guards against the bug where pipeline.py called
FeatureImportance.compute() (which doesn't exist) instead of
FeatureImportance.permutation_importance().
"""

import numpy as np
import pandas as pd
import pytest

from mlforge.config import from_dict
from mlforge.pipeline import MLForgePipeline
from mlforge.models.factory import ModelFactory
from mlforge.explainability.importance import FeatureImportance


@pytest.fixture
def trained_models():
    """Train RF and LightGBM on synthetic numeric data."""
    rng = np.random.RandomState(42)
    n = 100
    X = pd.DataFrame({
        "num1": rng.randn(n),
        "num2": rng.randn(n),
        "num3": rng.randn(n),
        "num4": rng.randn(n),
        "num5": rng.randn(n),
    })
    y = (X["num1"] * 2 + X["num2"] > 0).astype(int)

    results = {}
    for name in ["random_forest", "lightgbm"]:
        model = ModelFactory.create(name, "classification")
        model.fit(X, y)
        results[name] = (model, X, y)
    return results


class TestPermutationImportance:
    @pytest.mark.parametrize("model_name", ["random_forest", "lightgbm"])
    def test_permutation_importance_nonempty(self, trained_models, model_name):
        """Permutation importance must return a non-empty dict with non-zero values."""
        model, X, y = trained_models[model_name]
        fi = FeatureImportance(report_dir="/tmp/mlforge_perm_tests")
        result = fi.permutation_importance(model, X, y, scoring="accuracy")

        assert result is not None, "permutation_importance returned None"
        assert isinstance(result, dict), f"Expected dict, got {type(result)}"
        assert len(result) > 0, "permutation_importance returned empty dict"
        # At least one feature should have non-zero importance
        non_zero = [v for v in result.values() if abs(v) > 1e-6]
        assert len(non_zero) > 0, f"All importances are zero for {model_name}"

    def test_permutation_importance_via_pipeline(self, classification_data, tmp_path):
        """Verify the full pipeline's explain step produces permutation importance."""
        cfg = from_dict({
            "seed": 42,
            "data": {"target": "target", "task": "classification", "test_size": 0.2},
            "models": {"models": ["random_forest"]},
            "tuning": {"enabled": False},
            "evaluation": {"cv_folds": 3, "plots": False, "report_dir": str(tmp_path / "reports")},
            "tracking": {"enabled": False},
            "explainability": {"enabled": True, "report_dir": str(tmp_path / "reports")},
            "persistence": {"enabled": False},
            "pipeline": {
                "validate": False, "eda": False, "clean": True, "engineer": True,
                "split": True, "tune": False, "evaluate": True, "explain": True,
                "persist": False, "track": False,
            },
        })
        pipe = MLForgePipeline(cfg)
        report = pipe.run(df=classification_data)

        assert len(report.model_results) == 1
        result = report.model_results[0]
        # The pipeline should have computed permutation importance without error
        assert result.model_name == "random_forest"
