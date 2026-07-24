"""Smoke test: saved bundle reload produces identical predictions to source pipeline."""

import numpy as np
import pandas as pd

from mlforge.core import load_config
from mlforge.data import load_dataset, DatasetProfiler
from mlforge.registry import latest_bundle_path, load_bundle
from mlforge.training import Trainer

cfg = load_config("configs/titanic.yaml")
df = load_dataset(cfg.dataset.source)
profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
    df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
)
_, _, X_test, _, _, y_test = Trainer(cfg, profile).split(df)

path = latest_bundle_path(cfg.experiment_name, cfg.output.models_dir)
bundle = load_bundle(path)
print("Bundle:", path)

preds_bundle = bundle.predict(X_test)
preds_direct = bundle.pipeline.predict(X_test)
assert np.array_equal(preds_bundle, preds_direct), "bundle.predict != pipeline.predict"

# Reload a second time - identical predictions (round-trip determinism)
bundle2 = load_bundle(path)
preds2 = bundle2.predict(X_test)
assert np.array_equal(preds_bundle, preds2), "reload changed predictions!"

probs = bundle.predict_proba(X_test)
assert probs.shape == (len(X_test), 2)
acc = (preds_bundle == np.asarray(y_test)).mean()
print(f"Round-trip OK | test accuracy from reloaded bundle: {acc:.4f}")

# predict on dict records with a missing column (imputation path)
recs = [
    {"pclass": 1, "sex": "female", "age": 29.0, "fare": 120.0, "who": "woman",
     "adult_male": False, "alone": True},
    {"pclass": 3, "sex": "male", "age": 40.0, "fare": 7.25, "who": "man",
     "adult_male": True, "alone": True},
]
p = bundle.predict(recs)
pr = bundle.predict_proba(recs)
print("record preds:", p.tolist(), "probs:", np.round(pr[:, 1], 4).tolist())
assert p[0] != p[1] or abs(pr[0, 1] - pr[1, 1]) > 0.05, "predictions look constant"
print("BUNDLE ROUNDTRIP OK")
