"""Pipeline test: mini end-to-end train -> save -> load -> predict."""

import numpy as np

from mlforge.pipeline import run_training
from mlforge.registry import latest_bundle_path, load_bundle


def test_end_to_end_train_save_load_predict(clf_config, synthetic_classification_df):
    summary = run_training(clf_config, run_eda=False, run_explain=False)

    assert summary["task_type"] == "classification"
    assert summary["test_metrics"]["accuracy"] > 0.6  # beats naive on easy synth data
    assert len(summary["leaderboard"]) == 2

    # reload the persisted bundle and predict
    path = latest_bundle_path(clf_config.experiment_name, clf_config.output.models_dir)
    bundle = load_bundle(path)
    assert bundle.task_type == "classification"
    assert bundle.metrics["accuracy"] == summary["test_metrics"]["accuracy"]

    records = synthetic_classification_df.drop(columns=["target"]).head(5)
    preds = bundle.predict(records)
    assert preds.shape == (5,)
    probs = bundle.predict_proba(records)
    assert probs.shape == (5, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
