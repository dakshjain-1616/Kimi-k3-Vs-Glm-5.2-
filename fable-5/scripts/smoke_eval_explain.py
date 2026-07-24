"""Smoke test: evaluation + explainability on a quick Titanic training."""

import json
from pathlib import Path

import pandas as pd

from mlforge.core import load_config
from mlforge.data import load_dataset, DatasetProfiler
from mlforge.evaluation import Evaluator
from mlforge.explain import Explainer
from mlforge.training import Trainer

cfg = load_config("configs/titanic.yaml")
cfg.hpo.n_trials = 3
cfg.models.include = ["lightgbm", "logistic_regression"]

df = load_dataset(cfg.dataset.source)
profile = DatasetProfiler(cfg.features.max_onehot_cardinality).profile(
    df, target=cfg.dataset.target, task_type=cfg.dataset.task_type
)
result = Trainer(cfg, profile).train(df)

# ---- Evaluation ----
eval_dir = Path("reports/titanic/evaluation_smoke")
metrics = Evaluator(profile.task_type, eval_dir).evaluate(
    result.best_pipeline, result.X_test, result.y_test
)
print("METRICS:", json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}))
assert metrics["accuracy"] > 0.7, "accuracy too low"
assert metrics["roc_auc"] > 0.7, "roc_auc too low"
assert (eval_dir / "metrics.json").exists() and (eval_dir / "metrics.json").stat().st_size > 50
for f in ("confusion_matrix.png", "roc_curve.png", "pr_curve.png"):
    p = eval_dir / f
    assert p.exists() and p.stat().st_size > 5000, f"missing/empty {f}"
print("EVALUATION OK")

# ---- Explainability ----
exp_dir = Path("reports/titanic/explainability_smoke")
explainer = Explainer(profile.task_type, exp_dir, seed=cfg.seed)
res = explainer.explain(
    result.best_pipeline, result.X_test, result.y_test, model_name=result.best_model_key
)
shap_csv = pd.read_csv(exp_dir / "shap_importance.csv", index_col=0)
perm_csv = pd.read_csv(exp_dir / "permutation_importance.csv", index_col=0)
assert shap_csv["mean_abs_shap"].std() > 0, "SHAP values constant!"
assert perm_csv["importance"].std() > 0, "Permutation importances constant!"
assert (exp_dir / "shap_summary.png").stat().st_size > 5000
assert (exp_dir / "explanation_report.md").exists()
print("SHAP top:", dict(list(res["shap"]["top_features"].items())[:5]))
print("PERM top:", dict(list(res["permutation_importance"]["top_features"].items())[:5]))
print("EXPLAINABILITY OK")
