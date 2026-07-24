# MLForge — Acceptance Verification Log

All commands executed in the project venv on the sandbox host
(Linux, 4 CPU cores, no GPU). Date: 2026-07-24.

## 1. CLI exposes all 9 commands ✅
`mlforge --help` (exit 0) lists: **train, evaluate, predict, compare,
explain, benchmark, serve, clean, validate**.

## 2. Titanic classification (full run, 10 Optuna trials/model) ✅
`mlforge train --config configs/titanic.yaml`

| Requirement | Threshold | Achieved |
|-------------|-----------|----------|
| Test accuracy | ≥ 0.78 | **0.8380** |
| Test ROC-AUC | ≥ 0.80 | **0.8555** |

Best model: **xgboost** (cv_roc_auc 0.8722). Full leaderboard (8 models):
xgboost 0.8722 > gradient_boosting 0.8683 > random_forest 0.8681 >
catboost 0.8680 > extra_trees 0.8675 > lightgbm 0.8625 > svm 0.8581 >
logistic_regression 0.8559.
Bundle: `models/titanic/df879183dbfa480881999856a5ef81d1`.
Log: `logs/train_titanic_run1.log`.

## 3. California Housing regression (config change only) ✅
`mlforge train --config configs/california_housing.yaml`

| Requirement | Threshold | Achieved |
|-------------|-----------|----------|
| Test R² | ≥ 0.75 | **0.8446** |

MAE 0.3006, RMSE 0.4512. Best model: **catboost** (cv_r2 0.8375, 7 models).
Bundle: `models/california_housing/4679da5f70e74bb5bb38043c977bcc3c`.
Log: `logs/train_california_run1.log`.

## 4. Reproducibility (same seed → identical scores) ✅
Second `mlforge train --config configs/titanic.yaml` run (seed 42):
leaderboard CSVs of both runs compared programmatically on
[model, cv_roc_auc, n_trials, best_params] → **IDENTICAL** (only
wall-clock `tuning_seconds` differs, as expected).

## 5. Test suite ✅
`pytest -q` → **37 passed, 0 failures** (unit + integration + pipeline +
CLI + serving tests).

## 6. FastAPI serving ✅
Server started in background (`scripts/serve_test.sh`, port 8017) against
the Titanic bundle:
- `GET /health` → 200 `{"status":"ok",...}`
- `GET /model-info` → 200 with task type, metrics, input schema
- `POST /predict` (2 different passengers) → HTTP 200,
  predictions `[1, 0]`, probabilities `[0.991, 0.200]` — **input-dependent**
- `POST /predict` (child passenger) → HTTP 200, prediction `[1]`, p=0.719
Server stopped cleanly afterwards.

## 7. MLflow tracking ✅
`experiments/mlruns/` contains runs for both experiments with:
- params (dataset, seed, split sizes, HPO budget, best_* hyperparameters)
- metrics (per-model cv scores + test_accuracy/test_roc_auc/test_r2/...)
- artifacts (config_snapshot.yaml, leaderboard.csv, evaluation plots,
  explainability reports, logged sklearn model in cloudpickle format)

## 8. Explainability ✅
`reports/titanic/explainability/` and
`reports/california_housing/explainability/` contain shap_summary.png,
shap_importance.csv, permutation_importance.csv/png,
feature_importance.csv/png and explanation_report.md.
Values are non-constant (Titanic top SHAP: who_man, adult_male,
sex_female, fare, age with distinct magnitudes; std > 0 asserted in
smoke tests).

## 9. Docker + CI ✅ (static)
`docker/Dockerfile`, `docker/docker-compose.yml`, `docker/.env.example`,
`ci/github-actions.yml` present. Docker daemon unavailable in sandbox,
so the image build was not executed; compose file validated as YAML and
Dockerfile reviewed for correct multi-stage-free simple build.
