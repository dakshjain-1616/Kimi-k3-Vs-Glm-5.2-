"""Smoke test: trainer on Titanic with tiny budget + determinism check."""

from mlforge.core import load_config
from mlforge.data import load_dataset, DatasetProfiler
from mlforge.training import Trainer

cfg = load_config("configs/titanic.yaml")
cfg.hpo.n_trials = 3
cfg.models.include = ["logistic_regression", "lightgbm"]

df = load_dataset(cfg.dataset.source)
profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
    df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
)


def run():
    res = Trainer(cfg, profile).train(df)
    return res


r1 = run()
print(r1.leaderboard.to_string(index=False))
r2 = run()
col = f"cv_{r1.scoring}"
assert r1.leaderboard[col].tolist() == r2.leaderboard[col].tolist(), "NOT deterministic!"
assert (r1.leaderboard["n_trials"] == 3).all(), "n_trials not respected"
print("DETERMINISM OK | n_trials respected | best:", r1.best_model_key)
pred = r1.best_pipeline.predict(r1.X_test.head())
print("predict on held-out head:", pred.tolist())
