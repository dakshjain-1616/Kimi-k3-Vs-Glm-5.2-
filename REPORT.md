# Comparative Engineering Review of Two ML Automation Frameworks

**An independent, evidence-verified assessment**

| | |
|---|---|
| **Date** | 2026-07-20 |
| **Reviewer role** | Principal ML Engineer / Staff Software Engineer / Technical Architect |
| **Repository A** | `kimi-k3/` — package `automl` — authored by **Kimi K3** |
| **Repository B** | `glm-5.2/` — package `mlforge` — authored by **GLM 5.2** |
| **Final scores** | **A: 68 / 100 — B: 54 / 100** |
| **Method** | Independent review of each repo, then comparison. All critical claims reproduced by execution. |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Verification Methodology](#2-verification-methodology)
3. [The Decisive Finding](#3-the-decisive-finding)
4. [Independent Review — Repository A](#4-independent-review--repository-a-automl)
5. [Independent Review — Repository B](#5-independent-review--repository-b-mlforge)
6. [Scoring Rubric — Category by Category](#6-scoring-rubric--category-by-category)
7. [Score Summary](#7-score-summary)
8. [Bonus Evaluation](#8-bonus-evaluation)
9. [Comparative Analysis](#9-comparative-analysis)
10. [Final Verdict](#10-final-verdict)
11. [Appendix — Reproduction Commands](#11-appendix--reproduction-commands)

---

## 1. Executive Summary

Two AI models were given effectively the same specification: build a production-ready, modular ML automation framework for tabular data covering validation → EDA → feature engineering → training → HPO → evaluation → explainability → tracking → persistence → serving → deployment.

Both delivered. Both produce installable Python packages with working CLIs, FastAPI servers, Dockerfiles, Optuna tuning, SHAP explainability, MLflow tracking, and green test suites. On a superficial pass — file tree, README, `pytest` output — the two look comparable, and Repository B looks *better*: more code, more tests, more documentation, more design patterns.

Execution tells a different story.

**Repository A** scores **68/100**. It is the leaner, more procedural, less architecturally ambitious codebase. It also has working data-leakage detection, genuinely functional seed-based reproducibility, and a test suite whose assertions are load-bearing. It is broken for multiclass classification and its container healthcheck lies to orchestrators.

**Repository B** scores **54/100**. It is the more inventive codebase — YAML config inheritance, per-stage pipeline toggles, a proper model factory with a typed ABC, and better documentation. It also ships four critical, silent defects: a leakage detector that has never executed on any dataset, a regression comparator that promotes the *worst* model, a `seed` configuration field that does nothing at all, and a data cleaner that leaks the test set and mutates the target variable. Its flagship Titanic example reports **1.000 accuracy, precision, recall, F1, ROC-AUC and PR-AUC simultaneously** — and reports it as a success.

The gap between the two is not a gap in talent or ambition. It is a gap in **verification discipline**. Repository B designed better and checked less.

### Headline verified findings

| # | Repo | Finding | Status |
|---|---|---|---|
| 1 | B | Leakage detector is dead code — `ngroups()` `TypeError` swallowed by bare `except` | ✅ Reproduced |
| 2 | B | Flagship Titanic demo ships a target-leaked model reporting perfect 1.000 metrics | ✅ Reproduced |
| 3 | B | Best-model selection inverted for **all** regression tasks — picks the worst model | ✅ Reproduced |
| 4 | B | The `seed` config field is inert — output bit-identical at `seed: 42` and `seed: 999` | ✅ Reproduced |
| 5 | B | Path traversal from request body into `joblib.load` (pickle) — RCE path | ✅ Confirmed |
| 6 | A | Multiclass classification impossible — every 3-class run dies with a misleading error | ✅ Reproduced |
| 7 | A | `/health` returns HTTP 200 with no model loaded; Docker healthcheck reports healthy | ✅ Reproduced |
| 8 | A | `.dockerignore` in wrong directory → 2.0 GB `venv/` ships as build context | ✅ Confirmed |
| 9 | Both | Neither repository is under version control (`git log` fails in both) | ✅ Confirmed |

---

## 2. Verification Methodology

I did not accept either README, either `plans/plan.md`, or any secondary analysis at face value. The review proceeded in four passes:

**Pass 1 — Structural.** Full file trees, line counts per module, dependency manifests, packaging metadata.

**Pass 2 — Source reading.** Both packages read module by module, tracing the actual orchestration path in `pipeline.py` for each. Specific attention to the ordering of split vs. preprocessing vs. cleaning, since that ordering determines leakage safety.

**Pass 3 — Execution.** Both test suites run to completion. Both CLIs run end-to-end on the same Titanic dataset. Runtimes and outputs recorded.

**Pass 4 — Adversarial reproduction.** Every critical claim independently re-derived with purpose-built scripts: a synthetic linear dataset to test regression model selection, a synthetic 3-class dataset to test multiclass support, a seed-variation run to test reproducibility, and direct calls into the validator to test leakage detection.

### Baseline measurements

| Measurement | Repository A | Repository B |
|---|---:|---:|
| Source LOC (`src/`) | 2,562 | 5,761 |
| Test LOC | 588 | 1,140 |
| Test count | 45 | 83 |
| Test suite runtime | 223.8 s | 89.7 s |
| Test suite result | 45 passed | 83 passed |
| End-to-end `train` on Titanic | ✅ 88 s | ✅ 118 s |
| **Reported test ROC-AUC on Titanic** | **0.9161** | **1.0000** |
| Largest single file | `core/pipeline.py` (348) | `pipeline.py` (592) |
| Models supported | 9 | 9 |
| CLI subcommands | 9 | 9 |
| Docs (lines, excl. README) | 700 | 797 |
| README (lines) | 108 | 266 |
| LICENSE present | ✅ | ❌ |
| CONTRIBUTING present | ✅ | ❌ |
| CI in a location GitHub reads | ❌ (`ci/`) | ✅ (`.github/workflows/`) |
| Under version control | ❌ | ❌ |

Both suites are green. Both frameworks run. The difference is in what the numbers they produce actually mean.

---

## 3. The Decisive Finding

### 3.1 An impossible score

The seaborn Titanic dataset used by both repositories contains a column named `alive`, which is the target column `survived` re-encoded as a string. Verified:

```
survived    0    1
alive
no        549    0
yes         0  342
```

A perfect bijection. Any model given `alive` as a feature will achieve 100% accuracy while learning nothing.

**Repository A detected and dropped it.** From its run log:

```
2026-07-20 13:10:13 | INFO | automl | Dropping ID/leakage columns: ['alive']
...
2026-07-20 13:11:14 | INFO | automl | Test metrics: {'accuracy': 0.8305, 'precision': 0.9143,
                                       'recall': 0.6531, 'f1': 0.7619, 'roc_auc': 0.9161,
                                       'pr_auc': 0.8996}
```

The mechanism is a correlation heuristic in `validation/data_validator.py:109-132` combined with a target-bijection `groupby` check in `core/pipeline.py:125-151`. The resulting 0.916 test ROC-AUC is a plausible, defensible Titanic result.

**Repository B fed it to the model.** From its own committed `reports/titanic/pipeline_report.json`:

```json
"boolean_cols": ["adult_male", "alive", "alone"],
"encoders": { ..., "alive": "onehot", ... }
```

And its terminal output:

```
Training complete!
  Best model: random_forest (score=1.0000)
  random_forest: cv=1.0000, test={'accuracy': 1.0, 'precision': 1.0, 'recall': 1.0,
                                   'f1': 1.0, 'roc_auc': 1.0, 'pr_auc': 1.0}
  lightgbm:      cv=1.0000, test={'accuracy': 1.0, 'precision': 1.0, 'recall': 1.0,
                                   'f1': 1.0, 'roc_auc': 1.0, 'pr_auc': 1.0}
```

Six metrics, two models, all exactly 1.000. No warning was emitted. The pipeline reported success and the report file was committed to the repository.

### 3.2 Why B's safeguard did not fire

Repository B *has* a leakage detector. It knew the risk and built the defense. `data/validator.py:131-155`:

```python
def _check_leakage(self, df, target, report) -> None:
    """Flag columns that perfectly or near-perfectly predict the target."""
    y = df[target]
    for col in df.columns:
        if col == target:
            continue
        try:
            grouped = df.groupby(col, dropna=False)[target]
            n_groups = grouped.ngroups()          # ← line 141
            ...
        except Exception:
            # Non-hashable column values etc. — skip.
            continue                              # ← line 155
```

`ngroups` is a **property**, not a method. Calling it raises `TypeError`. Reproduced directly:

```
type(g.ngroups) = <class 'int'> -> 2
CALLING ngroups() RAISES: TypeError 'int' object is not callable

DataValidator().validate(titanic, target='survived')
  leakage issues found: []
  all issues:           ['duplicate_rows']
```

Every column raises. Every exception is swallowed by the blanket `except Exception: continue` on line 153. The detector has never flagged a single column on a single dataset in the entire life of the repository.

B's validation report for the leaked Titanic run reads:

```json
"validation": { "passed": true, "n_errors": 0, "n_warnings": 1,
                "summary": "Validation: PASSED (0 errors, 1 warnings)\n
                            [WARNING] duplicate_rows: 107 duplicate rows found" }
```

### 3.3 Why this is the decisive finding

This is a compound failure, and each layer matters:

1. **A one-character bug** (`ngroups()` instead of `ngroups`) — trivially made, trivially fixed.
2. **A blanket `except Exception`** that converted a loud `TypeError` into silence. B has 49 `except` clauses; 14 discard the error entirely.
3. **83 passing tests, none of which mention leakage.** `grep -rn "leak" tests/` returns nothing.
4. **An impossible output that was not questioned.** A perfect score on Titanic is a bug report, not a result.
5. **The artifact was committed.** `reports/titanic/pipeline_report.json` is in the repository.

Any one of these alone is a normal engineering mistake. All five together describe a process with no verification step. And the entire value proposition of an AutoML framework — the reason a user would trust it to run unattended over their data — is precisely that it will not do this.

---

## 4. Independent Review — Repository A (`automl`)

### 4.1 Philosophy and architecture

Lean, procedural, stage-ordered. 15 shallow subpackages, no file over 348 lines, no circular imports. The pipeline is a hardcoded list of `(name, function)` tuples executed in order (`core/pipeline.py:277-289`).

The abstractions promised in `plans/plan.md` were largely abandoned:

| plan.md promised | Reality |
|---|---|
| `Dataset` class wrapping DataFrame | Does not exist — raw `pd.DataFrame` passed around |
| `PipelineStage` abstract base | Does not exist — plain functions |
| `ModelRegistry` singleton | Does not exist — `MODEL_REGISTRY` is a dict literal |
| `TransformerRegistry`, `MetricRegistry` | Do not exist at all |
| `ExperimentTracker`, `Config`, `PipelineContext` | ✅ These three do exist |

Abandoning them was the **right call** — an ABC with one implementation is speculative complexity. The problem is that `docs/architecture.md` still advertises them, so the documentation describes a system that isn't there.

### 4.2 Strengths

- **Leakage discipline that works.** Preprocessor fit on train only (`pipeline.py:181`), then `.transform()` on val and test. Verified by a genuinely non-trivial test at `test_preprocessing.py:39-50` that asserts train-fit and full-fit scaler means **differ**.
- **Reproducibility that works.** Seeds threaded through splits, models, CV splitters, the Optuna sampler, SHAP sampling and permutation importance. `test_pipeline_deterministic` re-runs the entire pipeline and compares every float metric.
- **Serving-skew prevention.** The fitted preprocessor is persisted *with* the model as a single bundle (`persistence/registry.py:38`), so inference cannot drift from training.
- **Mature HPO.** Optuna with a seeded TPE sampler, `MedianPruner(n_startup_trials=5, n_warmup_steps=1)`, CV-in-objective with per-fold intermediate reporting for pruning, and wall-clock timeout support.
- **Battle-tested MLflow wrapper.** 500-character value truncation, 100-key chunking, and a `TypeError` shim for the MLflow 2.x → 3.x `artifact_path` → `name` kwarg rename (`core/tracking.py:90-93`). These are edges you only handle after hitting them.
- **Container hygiene.** Multi-stage Dockerfile, **non-root `USER appuser`**, `libgomp1` correctly installed in both stages for LightGBM/XGBoost, models mounted rather than baked.
- **Multi-seed benchmarking.** A `benchmark` CLI command that runs the pipeline across seeds and reports metric variance — thoughtful and uncommon.

### 4.3 Critical defects

**A-1 — Multiclass classification is entirely broken. 🔴**

`tuning/optuna_tuner.py:33` calls bare `roc_auc_score(y_true, y_pred)`. For >2 classes, line 70 passes the full `(n, k)` probability matrix, and sklearn raises. Reproduced via the CLI on a synthetic 3-class dataset:

```
File ".../automl/core/pipeline.py", line 208, in stage_compare
    raise PipelineError("All models failed — see logs for details")
automl.core.exceptions.PipelineError: All models failed — see logs for details
```

Tuning is enabled by default, so **no 3+-class dataset can be trained**. The README's claim of handling "any structured/tabular dataset" is false. The error message compounds the problem: every model trained fine — the *scorer* crashed. The same landmine sits at `explainability/explainer.py:83`.

**A-2 — `/health` returns 200 with no model loaded. 🔴**

Reproduced:

```
HEALTH status: 200
body: {'status': 'model_not_loaded', 'model_path': '/nonexistent.joblib', 'error': ''}
```

`docker/Dockerfile:34-36` healthcheck only asserts `.status == 200`. A container with no model passes Docker health, passes a Kubernetes readiness probe, receives production traffic, and 503s every request. One-line fix; severe consequence.

**A-3 — SMOTE applied before tuning CV. 🔴**

`pipeline.py:187-192` resamples the training split (correct at that level), but the oversampled matrix is then handed to `StratifiedKFold` inside the tuner (`optuna_tuner.py:65`). Synthetic points interpolated from a row in fold A land in fold B. Tuning scores are optimistically biased and hyperparameters are selected against that bias. `features/imbalance.py:6-7` claims the exact opposite: *"applied ONLY to the training folds."*

**A-4 — `.dockerignore` in the wrong directory. 🟠**

It lives at `docker/.dockerignore`. Docker only honors `.dockerignore` at the build context root, and the context is the repo root. The file's contents are correct and comprehensive; they are also entirely ineffective. `venv/` is 2.0 GB and ships to the daemon on every build.

**A-5 — Silent swallow in leakage detection. 🟠**

`pipeline.py:146` is a bare `except Exception: pass` around the leakage-detection `groupby`. A leaky column can go undropped with no log line at all. This is the same class of bug that killed B's detector — A's happens to work, but the safety net is equally absent.

**A-6 — CI can never run; three configs reference missing datasets. 🟡**

`ci/github-actions.yml` is not in `.github/workflows/`; there is no `.github` directory. The "Lint" step is `python -m compileall`, which checks syntax and nothing else. Meanwhile `configs/adult_income.yaml`, `configs/churn.yaml` and `configs/credit_default.yaml` point at CSVs that do not exist, and `test_config.py:21` "validates" them by asserting the path string ends in `.csv`.

**A-7 — Other issues. 🟡**

- No target label encoding anywhere — XGBoost silently vanishes from the leaderboard on string targets.
- `tuning.scoring` accepts any string; a wrong one produces `"All models failed"` after every model trained successfully.
- MLflow absent → hard `ImportError` crash at default config; degradation is config-gated, not availability-gated.
- `pipeline.py:326` — `tracker.log_metrics({v and f"{row.model}.{col}": v})` logs a metric literally named `"0.0"` when any validation metric is exactly zero.
- `registry.json`'s `"best"` entry is actually "last written," despite README and docstring claiming otherwise.
- Logging configured at *import* time, so `logs/` is created in the CWD before any config is read; `output.logs_dir` can therefore never work.
- Dead code: `features/feature_selection.py` (entire module), `cross_validation/cv.py` (imported but never called; the tuner reimplements it inline), `core/utils.py:31 timer`, `models/base.py:25 default_params`, `ModelError`, and two dead seed lines.

---

## 5. Independent Review — Repository B (`mlforge`)

### 5.1 Philosophy and architecture

Layered, pattern-heavy, configuration-first. All 11 layers declared in `plans/plan.md` physically exist. `pipeline.py` (592 lines) is **not** a god-object by structure — it is nine `_stage_*` methods, each delegating to a layer. That part is sound.

Deviations from the plan:

- **The imbalance layer was abandoned mid-flight.** `features/imbalance.py` is fully written (90 lines, SMOTE / undersampling / class weights) and **imported by nothing**. `configs/classification.yaml:10` still sets `imbalance_strategy: auto`, which does nothing. `imbalanced-learn` is a declared dependency for dead code.
- **`models/regressors.py` is a stub dressed as a module.** Its docstring claims "Wraps 8 regressors." It defines one class and re-exports seven names from `classifiers.py` that nothing imports from there.
- **~15 function-local imports** inside `pipeline.py` stage methods, which hides the dependency graph from static analysis.

### 5.2 Strengths

These are real and should not be lost in the criticism below:

- **The model layer is the best-engineered component across both repositories.** A `ModelWrapper` ABC (`models/base.py:20-110`) giving a uniform surface over sklearn / XGBoost / LightGBM / CatBoost, with sensible `feature_importances_` → `coef_` fallback; a task-tagged `REGISTRY`; and a `ModelFactory.create` that validates task support and raises genuinely useful errors.
- **YAML config inheritance via `extends:`** (`config.py:228-250`). Neither plan asked for this. It is the single best idea in either repository and scales well to a team sharing a base config.
- **Per-stage pipeline toggles** — `pipeline: {eda: false, tune: true, explain: false, ...}`. Real operational flexibility.
- **Genuinely leak-proof feature engineering.** `engine.py:157-162` composes a real sklearn `Pipeline` (`BoolCaster` → `ColumnTransformer` → selector) fit on train only. Architecturally stronger than A's manual stage ordering, because the sklearn contract enforces it rather than a list order.
- **Richer serving surface** — `/health`, `/models`, `/models/{id}`, `/predict`, `/predict/batch`.
- **Better documentation volume and quality.** `docs/cli-reference.md` (191 lines) and `docs/serving.md` (169 lines) are the strongest docs in either repo.
- **Better repo hygiene in places A lacks:** `Makefile`, `py.typed`, `__main__.py`, `.dockerignore` correctly at root, CI in `.github/workflows/`, healthcheck with `--start-period`.
- **Better structured test tree** (`tests/unit`, `tests/integration`, `tests/pipeline`) and a 2.5× faster suite.
- **A good observability primitive** — `pipeline_report.json` captures detection, validation, cleaning, split, feature info, per-model results and artifacts in one file.

### 5.3 Critical defects

**B-1 — Leakage detection is dead code. 🔴** Covered in full in [§3](#3-the-decisive-finding). Never fired on any column of any dataset.

**B-2 — Best-model selection is inverted for every regression task. 🔴**

`pipeline.py:560` always maximizes:

```python
val = r.test_metrics.get(metric_key, r.cv_score)
if val > best_val:          # always maximize
```

Default regression scoring is `neg_root_mean_squared_error`, which `_primary_metric_key` maps to the test-metric key `"rmse"` — but `metrics.py:100` returns **positive** RMSE. Maximizing positive RMSE selects the worst model. Reproduced on a purely linear synthetic dataset:

```
random_forest      rmse=0.9158  r2=0.9389
linear_regression  rmse=0.3402  r2=0.9916    ← clearly the better model

Best model: random_forest (score=0.9158)     ← the worse model was selected and persisted
```

Silent. No warning. The wrong model becomes the persisted "best" artifact. `mae` has the same inversion.

No test caught this because `tests/integration/test_pipeline.py:60-83` runs regression with exactly **one** model, so the comparison branch never executes. This is the single highest-value missing test in the repository.

**B-3 — The `seed` config field is inert. 🔴**

`cfg.seed` has exactly one consumer: a call to `set_seed()`, which seeds `random`, `numpy` and `PYTHONHASHSEED`. It is threaded into nothing else. Every model default, every search space, the Optuna sampler, the feature selector, the cleaner's IsolationForest and permutation importance all hardcode literal `42`.

Reproduced — identical data, only `seed` changed:

```
seed: 42   → rmse = 0.9158186647481046
seed: 999  → rmse = 0.9158186647481046     ← bit-identical
```

The documented reproducibility knob does nothing. `utils.py:89-91`'s docstring claims `set_seed` seeds "xgboost, lightgbm, catboost, optuna" — the body seeds none of them. Separately, CV is passed as a bare integer, so sklearn defaults to `shuffle=False`; on any date-ordered or target-sorted CSV this produces systematically wrong CV estimates.

**B-4 — Test-set leakage through the cleaner, plus target mutation. 🔴**

`pipeline.py:159-165`:

```python
if cfg.pipeline.clean:
    df = self._stage_clean(df)      # line 161 — fit_transform on the FULL dataset
if cfg.pipeline.split:
    self._stage_split(df)           # line 165 — split happens AFTER
```

`DataCleaner.fit` computes imputation means, medians, modes and IQR bounds over **every row including the test set**. On by default.

Worse: `cleaner.py:64` selects numeric columns from a DataFrame that **still contains the target**, because the split hasn't happened. For regression this means the outlier pass IQR-clips the target variable itself and the missing-value pass imputes it — silently changing the learning problem.

A latent time bomb sits in the same path: `cleaner.py:160` uses chained assignment (`series.clip(..., inplace=True)` on a slice). It works on the installed pandas 2.3.3 but becomes a **silent no-op** under pandas 3.0 copy-on-write — while still reporting outliers as handled. `requirements.txt` pins `pandas>=1.5` with no upper bound.

**Secondary leakage:** `pipeline.py:339` transforms all of `X_train` once, then hands the dense matrix to the tuner and to `cross_val_score`. The scaler, the variance selector and — critically — the `TargetEncoder` were all fit on the *entire* training set including each CV validation fold. Every reported `cv_score` is optimistically biased, and HPO optimizes against a leaky objective. `engine.py:2` advertises the pipeline as "leak-proof"; it is leak-proof with respect to the test set only.

**B-5 — Pickle deserialization from an unsanitized request body. 🔴**

`model_store.py:68` builds `run_dir = self.model_dir / model_id` with zero sanitization, then line 73 calls `joblib.load(pipeline_path)` — which is pickle. `model_id` arrives from the untrusted request body (`schemas.py:13` → `app.py:120` → `inference.py:45`). Confirmed the path escapes the model directory:

```
Path('models') / '../../../tmp/evil'  →  /home/tmp/evil
```

Any attacker-writable path on the host becomes remote code execution. The `/models/{id}` route is incidentally protected by Starlette's path matching; the JSON body is not.

**B-6 — No input validation on `/predict`, and container runs as root. 🔴**

`schemas.py:14` accepts `Dict[str, Any]` — any keys, any types. `inference.py:103-104` contains a comment admitting it: *"We can't easily know original columns, so just predict with what we have."* But `metadata.feature_names` is available two lines away and unused. Missing columns → opaque 500; extra columns → silently dropped; wrong dtypes → confidently wrong predictions. No batch size cap, so one large POST OOMs the process.

The Dockerfile is multi-stage with a good healthcheck but has **no `USER` directive** — it runs as root, in a file labelled "Production-ready." CORS is `allow_origins=["*"]` with `allow_credentials=True`, the combination browsers reject. `app.py:52` hardcodes the demo dataset names `["titanic", "titanic_pipeline"]` into the production serving path.

**B-7 — Error handling polarity is inverted. 🔴**

49 `except` clauses, no bare `except:`, no custom exception hierarchy — everything is `except Exception`. **14 discard the error entirely** (`pass` or `logger.debug`). Three separate places swallow into an `{"error": ...}` dict that nothing inspects, so an explainability stage that fails completely still produces a "successful" run report.

Meanwhile `cli.py` has **no top-level handler at all** — any config or data error dumps a raw traceback at the user. Library internals swallow everything; the user-facing layer catches nothing. This is exactly backwards, and B-1 is the direct consequence.

**B-8 — No pruning; regression HPO silently locked to 2 folds. 🟠**

No `optuna.pruners`, no `trial.report()`, no `should_prune()` anywhere. Separately, `optuna_tuner.py:127`:

```python
cv = min(cfg.cv_folds, max(2, min(np.unique(y, return_counts=True)[1])))
```

For a continuous target every value is unique, so counts are all `1` → `max(2,1)=2` → `cv=2`. A correct class-count guard applied unconditionally to both task types. `cv_folds: 5` is silently ignored for **every** regression task.

Trial failures are triple-swallowed (objective returns `±1e9`, `study.optimize(catch=(Exception,))`, logged at `debug`). If all N trials fail, `study.best_trial` returns the `-1e9` trial and the pipeline reports it as a successful tuning result.

**B-9 — MLflow tracking collapses on multi-model runs. 🟠**

`pipeline.py:353` starts a single run for all models and ends it after the loop. MLflow rejects re-logging `model` with a different value, and that rejection is swallowed at debug. Result: one run holding the first model's params with overwritten, interleaved metrics. Every tracker method wraps in `except Exception → logger.debug`, so at default INFO level a run that logged **zero** params and **zero** metrics is indistinguishable from success. `ExperimentManager` is never called from anywhere. `tracking: true, persist: false` silently logs no model.

**B-10 — Config system has zero validation. 🟠**

Not a single check anywhere in `config.py`. Unknown keys are silently discarded (`config.py:206`), so `test_sixe: 0.3` yields the default with no warning. A broken `extends:` path is silently ignored, giving bare defaults. No range checks — `test_size: 1.5`, `cv_folds: 0`, `task: "clasification"` all load fine and fail deep in the stack.

This failure mode is live inside the repo's own tests: `tests/pipeline/test_permutation_importance.py:64` passes `"explainability": {"report_dir": ...}`, which isn't a field of `ExplainabilityConfig` and is silently dropped.

**`data.val_size` is worse than dead — it is destructive.** The splitter correctly produces `X_val`/`y_val`; the pipeline uses only `X_train` and `X_test`. Setting `val_size: 0.2` silently deletes 20% of your training data and never uses it.

Seven config fields are declared, documented in `configs/default.yaml`, and consumed by nothing: `models.random_state`, `models.n_jobs`, `models.task`, `evaluation.cv_folds`, `evaluation.scoring`, `persistence.save_pipeline`, `features.imbalance_strategy`.

**B-11 — Test suite has structure but little load-bearing content. 🟠**

- `tests/unit/test_tracking.py` — all three tests call methods and assert **nothing**. Given that every tracker method swallows its own exceptions, these pass whether MLflow logs anything or not.
- `tests/pipeline/test_permutation_importance.py` documents in its header the bug it exists to guard against, then asserts only `len(report.model_results) == 1` and the model name — nothing about the importance output it is named for.
- Tuning is tested by `assert best_params is not None`, which `{}` satisfies.
- Zero tests for leakage, determinism, config validation, regression model selection, or serving robustness beyond a 404.
- **CI lint is theater**: `ruff check src/ tests/ || true` and `black --check src/ tests/ || true`. Lint failures cannot break the build.
- **`tests/integration/test_cli.py:70` invokes `mlforge clean --all`**, which `shutil.rmtree`s relative `reports/`, `models/` and `mlruns/` with **no confirmation prompt** — in the developer's real working directory, on every test run.

**B-12 — Docstrings that state the opposite of the code. 🟡**

`engine.py:2` — "leak-proof". `utils.py:89` — claims to seed four libraries it does not touch. `regressors.py:8` — "Wraps 8 regressors"; wraps 1. `scaling.py:31` — claims `task` affects the auto choice; `select_scaler` ignores `task` and always returns `"robust"`.

---

## 6. Scoring Rubric — Category by Category

### 6.1 Repository Architecture — A: 7.5 / 10 · B: 7.0 / 10

**A (7.5).** Fifteen shallow subpackages, no file over 348 lines, no circular imports, and a legible linear stage flow. Abandoning the planned `PipelineStage` ABC and registry singletons in favour of plain functions was correct — an interface with one implementation is speculative complexity, and the rubric asks that overengineering be penalized. *Deductions:* `run_pipeline(stages=[...])` filters by name with no dependency checking, so any subset outside the two hardcoded CLI combinations raises `KeyError`; `core/pipeline.py:243` reaches back into the model registry to recover a flag the leaderboard should have carried, and the CLI then re-derives that same flag by string-matching class names — two sources of truth; and the documentation still describes the abandoned abstractions.

**B (7.0).** All eleven declared layers exist, `pipeline.py` is properly decomposed into nine delegating stage methods, and the model layer is the strongest single component in either repository. *Deductions:* 2.25× the source lines for a comparable feature set, including a fully-written 90-line module that nothing imports and a 56-line module that is a no-op; ~15 function-local imports that hide the dependency graph; and a declared architecture that exceeds the delivered architecture, which is precisely where the defects live.

### 6.2 Project Organization — A: 3.5 / 5 · B: 4.0 / 5

**A (3.5).** Logical layout, `LICENSE`, `CONTRIBUTING.md`, a real `.ipynb` notebook. *Deductions:* CI file in `ci/` where GitHub will never read it; root clutter from committed artifacts (`predictions.csv`, `mlruns/`); `.dockerignore` in a directory Docker does not consult.

**B (4.0).** CI in the correct `.github/workflows/`, `Makefile`, `py.typed`, `__main__.py`, `.dockerignore` correctly at root, `configs/examples/` nesting, cleaner root. *Deductions:* no `LICENSE`, no `CONTRIBUTING.md`, and `notebooks/quickstart.ipynb` is actually a `.py` file beside a `.gitkeep`.

### 6.3 Configuration & Reproducibility — A: 7.0 / 10 · B: 4.0 / 10

This is one of the two widest gaps, and reproducibility is an explicit rubric priority.

**A (7.0).** Pydantic v2 with `Literal` enums on strategy fields — real type validation that catches typos. Seeds genuinely threaded through splits, models, CV splitters, the Optuna sampler, SHAP sampling and permutation importance, and *verified* by a determinism test that re-runs the entire pipeline and compares floats. *Deductions:* exactly one `field_validator` in the whole file, so `test_size`, `n_trials`, `cv_folds` and `shap_sample_size` are unbounded; `tuning.scoring` accepts any string and a wrong one produces a misleading late failure; five dead config fields; and two dead seed lines (`PYTHONHASHSEED` set after interpreter start is a no-op; `splitter_seed` is computed and never used) that read as features and aren't.

**B (4.0).** The better *design*: typed dataclasses, `extends:` inheritance, per-stage toggles — genuine engineering credit. *Deductions:* **zero validation of any kind**, with unknown keys silently discarded (demonstrated live inside B's own test suite); the primary reproducibility knob empirically proven inert; seven dead config fields; `val_size` that silently destroys training data; and unshuffled, unseeded CV. A configuration system whose reproducibility field does nothing has failed at the category's core, however elegant its inheritance mechanism.

### 6.4 Data Engineering Pipeline — A: 7.0 / 10 · B: 3.5 / 10

The widest gap, and the most consequential.

**A (7.0).** Preprocessor fit on train only and *tested* with a real assertion comparing train-fit against full-fit scaler statistics. Leakage detection empirically works — it dropped `alive`. Fitted preprocessor persisted with the model, eliminating training/serving skew. *Deductions:* detection, validation and cleaning all run on the full dataset, so column-drop decisions are informed by test rows; SMOTE runs before tuning CV, a real leak whose docstring claims the opposite; duplicates dropped pre-split; feature selection isn't implemented at all despite two config fields advertising it; no target label encoding, so XGBoost silently vanishes on string targets; and leakage safety rests on stage *ordering* rather than the sklearn contract, so one reorder destroys it.

**B (3.5).** Feature engineering is genuinely train-only inside a real sklearn `Pipeline` + `ColumnTransformer` — architecturally the stronger mechanism, and it earns real credit. *Deductions:* the cleaner is fit on the full dataset before the split, on by default; for regression it clips and imputes **the target variable itself**; CV runs on pre-transformed data so the target encoder crosses fold boundaries; the imbalance module is dead; and the one safeguard against all of this has never executed. The observable outcome — a committed report showing 1.000 across six metrics — is the evidence.

### 6.5 Model Training Pipeline — A: 6.0 / 10 · B: 5.0 / 10

**A (6.0).** Nine models; methodologically sound selection (tune by CV on train → refit on full train → score on a held-out validation split → rank; test set untouched until evaluation); genuinely good registry error messages distinguishing unknown-model from wrong-task. *Deductions:* multiclass is entirely broken; `cross_validation/cv.py` is imported but never called while the tuner reimplements it inline, and the only test of it tests dead code; `comparator.py:69` swallows every per-model failure into a log line, which combines with `pipeline.py:209` to produce the framework's worst message — `"All models failed"` when all of them succeeded.

**B (5.0).** Nine models behind the best abstraction in either repo — a typed ABC, task-tagged registry, and a validating factory. *Deductions:* best-model selection is inverted for **all** regression tasks, verified, silent, and it poisons the persisted artifact; CV folds silently capped at 3 and read from the *tuning* config while `evaluation.cv_folds` sits unused; `_build_full_pipeline` assembles a `Pipeline` from pre-fitted parts without re-fitting, which works but would misbehave silently if anyone called `.fit()`.

A takes this narrowly: a loud crash on one task category is more discoverable than a silent wrong answer on another, though B's abstraction is the better foundation.

### 6.6 Hyperparameter Optimization — A: 3.5 / 5 · B: 2.5 / 5

**A (3.5).** Seeded TPE, `MedianPruner` with warmup, CV-in-objective with per-fold intermediate reporting at the correct granularity for pruning, wall-clock timeout honoured. A proper implementation. *Deductions:* `tuning.scoring` does not actually affect tuning — the objective is always `roc_auc`/`r2` and `scoring` only renames the leaderboard ranking column, which is silently incoherent; `LogisticRegression` suggests `liblinear` but never tunes `penalty`, making its main advantage unreachable; `LinearRegression` has an empty space so Optuna runs N identical no-op trials.

**B (2.5).** CV-in-objective, per-model spaces for all nine models, reasonable ranges. *Deductions:* no pruning of any kind; regression CV silently forced to 2 folds regardless of configuration; trial failures triple-swallowed such that an all-failed study reports a `-1e9` trial as the best result; sampler seed hardcoded; `best_params` records only suggested values, so the persisted record of what was trained is incomplete.

### 6.7 Model Evaluation — A: 7.0 / 10 · B: 6.5 / 10

**A (7.0).** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix; MAE/RMSE/R²; plots for both task types; `leaderboard.csv` and `leaderboard.png`; a multi-seed `benchmark` command. `average` auto-switches binary/weighted, `zero_division=0` set. *Deductions:* `evaluation.metrics` narrows the test report but not the leaderboard — half-wired; multiclass silently drops AUC, which is correct in isolation but interacts fatally with model selection; no calibration or learning curves.

**B (6.5).** Same metric set plus MAPE with a zero-guard, symmetric coverage across both tasks, proper multiclass OvR branch for ROC-AUC, and `pipeline_report.json` is a better structured observability artifact than anything in A. *Deductions:* PR-AUC passes binary probabilities unconditionally so it is wrong for multiclass and silently becomes `nan`; `compute_metrics` drops the `average` argument, hardcoding binary; no log-loss, balanced accuracy, MCC or per-class report.

### 6.8 Explainability — A: 3.5 / 5 · B: 3.5 / 5

Genuinely comparable, with symmetric strengths and an identical flaw.

**A (3.5).** Tree/Kernel dispatch on a model flag, k-means background summarization, permutation importance always run as a model-agnostic baseline, built-in importances when shapes match, and a markdown report that records *which* explainer actually ran — good provenance. *Deductions:* the SHAP block mutates the sample variables before the try/except boundary, so a SHAP failure silently shrinks the permutation sample; for a 3-class model it silently explains class 0; `scoring="roc_auc"` is unguarded for multiclass.

**B (3.5).** Three-way tree/linear/kernel dispatch with a two-level fallback — the richer dispatch. *Deductions:* `SVC`/`SVR` are listed as linear models, so every SVM run fails its primary explainer and burns a full attempt plus a warning before the fallback rescues it; multiclass silently discards all classes but the last with no indication in the output; `FeatureImportance.explain()` is dead and its body duplicated at two call sites.

### 6.9 Experiment Tracking — A: 3.5 / 5 · B: 2.0 / 5

**A (3.5).** A full wrapper that no-ops cleanly when disabled, with context-manager lifecycle, param flattening, 500-character truncation, 100-key chunking, and a `TypeError` shim for the MLflow 2.x→3.x kwarg rename. These are edges you only handle after hitting them in production. *Deductions:* hard `import mlflow` crashes when MLflow is absent under the default config — degradation is config-gated, not availability-gated; the `{v and f"..."}` typo logs a metric literally named `"0.0"`; 29 lines of MLflow plumbing inlined into the stage loop as an `if/elif` chain.

**B (2.0).** The abstraction exists and is reasonably shaped. *Deductions:* one run for all models, so params and metrics collide and overwrite; every method swallows to `debug`, making a run that logged nothing indistinguishable from success; `ExperimentManager` never called from anywhere; three tests that assert nothing at all; hard module-scope import; `track: true, persist: false` silently logs no model; and B's own example config ships with tracking disabled.

### 6.10 Deployment Readiness — A: 6.0 / 10 · B: 4.5 / 10

**A (6.0).** App-factory with `lifespan` for one-time model load, 503 when the model is absent, 422 on `InferenceError`, Pydantic `min_length`. Multi-stage Dockerfile, **non-root `USER`**, `libgomp1` correctly staged in both layers, models mounted rather than baked, compose file with MLflow. *Deductions:* `/health` returns 200 with no model, and the healthcheck only asserts 200, so a dead container is reported healthy; `.dockerignore` in the wrong directory ships a 2.0 GB context; no auth, rate limiting or payload cap; only `InferenceError` is caught, so a wrong dtype yields a 500 with a stack trace where a 422 belongs; no `--start-period`.

**B (4.5).** Five endpoints including batch prediction, sensible 404/422/500 mapping, multi-stage build, healthcheck **with `--start-period`**, and a 169-line serving guide. *Deductions:* runs as **root**; unsanitized `model_id` from the request body flows into `joblib.load`, an RCE path; zero feature validation with a code comment admitting it; invalid CORS (`*` plus credentials); module-level service instantiation at import; deprecated `on_event` whose body is `except Exception: pass`; unbounded model cache; exception text leaked to clients; demo dataset names hardcoded into the serving path.

Extra endpoints do not offset arbitrary deserialization from a request body.

### 6.11 Testing — A: 3.5 / 5 · B: 3.0 / 5

**A (3.5).** Forty-five tests, all real assertions rather than smoke tests: train-fit vs full-fit scaler means must *differ* (an actual leakage test); quality floors (`roc_auc > 0.7`, `r2 > 0.5`) rather than `is not None`; determinism verified by re-running the whole pipeline; a planted target-bijective column asserted into `dropped_columns`; a full bundle round-trip through the predictor; a real HTTP round trip; and a chained CLI train → predict → evaluate → explain asserting artifacts on disk between steps. *Deductions:* no unit/integration separation; multiclass, string targets, the SMOTE path, regression through the API/CLI and every `except` branch are all uncovered; one test exercises dead code; `test_config.py` "validates" five configs by asserting a `.csv` suffix while three of those files don't exist.

**B (3.0).** Eighty-three tests, proper directory separation, 2.5× faster, with genuinely good leaf-module coverage — metric values checked against known-correct cases and all nine models parameterized across both tasks. *Deductions:* three tracking tests assert nothing; the regression test uses one model so the selection inversion never executes; zero leakage tests, zero determinism tests, zero config-validation tests; tuning satisfied by `{}`; CI lint neutered with `|| true`; and the integration suite `rmtree`s the developer's real working directory on every run. B's suite is larger and greener; A's is load-bearing. Test count is not test value.

### 6.12 Documentation — A: 3.5 / 5 · B: 3.5 / 5

**A (3.5).** Eight docs files (700 lines) plus README, `LICENSE`, `CONTRIBUTING.md` and a real `.ipynb`. Module docstrings frequently explain *why* — one-hot vs ordinal by cardinality, SQLite vs the deprecated file store. *Deductions:* `docs/extensibility.md` documents a wrapper interface (`supports_classification`) that does not exist, so following the docs produces a silently broken wrapper; README claims five configs work out of the box when three reference missing datasets; a CI badge for a workflow that cannot run; docstrings in four modules asserting guarantees the code does not provide.

**B (3.5).** 1,063 lines across six files plus a 266-line README; `cli-reference.md` and `serving.md` are the strongest individual documents in either repository. *Deductions:* no `LICENSE` and no `CONTRIBUTING.md` — the two most load-bearing files for the open-source question; `quickstart.ipynb` is a `.py`; and docstrings that state the opposite of the code in four separate modules, including the "leak-proof" claim that §3 disproves.

Even. A's edge in repo-essential files offsets B's edge in prose volume and quality.

### 6.13 Code Quality — A: 3.5 / 5 · B: 3.0 / 5

**A (3.5).** `from __future__ import annotations` throughout, well-annotated module-level functions, seven custom exceptions, eight `except Exception` clauses that each survive individual audit, and no bare `except:`. *Deductions:* `models/registry.py` is entirely unannotated across all nine `build()` and `optuna_search_space()` methods, and the subclass signatures diverge from the base, so calling through the ABC is a `TypeError`; `supports_proba` overridden as a class-attribute lambda; no mypy or ruff configuration, with "Lint" in CI being `compileall`; roughly 100 lines of dead code.

**B (3.0).** `py.typed`, 60% docstring coverage, 68% return-annotation coverage, no bare `except:`, and a clean factory/ABC design. *Deductions:* 49 `except Exception` clauses of which 14 discard the error entirely — not a style nit but the direct mechanism by which B-1 survived; no custom exception hierarchy; the orchestrator's hot path unannotated; roughly 200 lines of dead code including two entire modules; and four docstrings that state the opposite of what the code does.

### 6.14 Production Readiness — A: 3.0 / 5 · B: 2.0 / 5

**A (3.0).** Rotating file handler, custom exception hierarchy, non-root container, honest 503 path when the model is absent, tracking that no-ops when disabled, and a multi-seed benchmark command for variance estimation. *Deductions:* logging configured at import time, so `logs/` appears in the CWD before any config is read and `output.logs_dir` can never work; `/health` lies to orchestrators; no auth, rate limiting or payload cap; MLflow absence is a hard crash; CI never runs; `registry.json`'s "best" is really "last written."

**B (2.0).** Structured per-module loggers, a healthcheck with `--start-period`, per-stage toggles for operational control, and a good structured run report. *Deductions:* root container; RCE path; zero input validation; 14 silent exception swallows; no custom exceptions and no top-level CLI handler, so users see raw tracebacks; duplicate log handlers accumulating per in-process run; `clean --all` performing unconfirmed recursive deletion; entirely unbounded dependency ranges with a known pandas 3.0 silent-no-op waiting; and an inert seed.

---

## 7. Score Summary

| Category | Repository A | Repository B |
|-----------|-------------:|-------------:|
| Repository Architecture (10) | 7.5 | 7.0 |
| Project Organization (5) | 3.5 | 4.0 |
| Configuration & Reproducibility (10) | 7.0 | 4.0 |
| Data Pipeline (10) | 7.0 | 3.5 |
| Training Pipeline (10) | 6.0 | 5.0 |
| Hyperparameter Optimization (5) | 3.5 | 2.5 |
| Evaluation (10) | 7.0 | 6.5 |
| Explainability (5) | 3.5 | 3.5 |
| Experiment Tracking (5) | 3.5 | 2.0 |
| Deployment (10) | 6.0 | 4.5 |
| Testing (5) | 3.5 | 3.0 |
| Documentation (5) | 3.5 | 3.5 |
| Code Quality (5) | 3.5 | 3.0 |
| Production Readiness (5) | 3.0 | 2.0 |
| **Final Score** | **68 / 100** | **54 / 100** |

Neither score is a passing grade for production. The 14-point gap reflects that A's defects are mostly *mechanical* (wrong directory, missing kwarg, wrong status code) while B's are mostly *epistemic* (the framework does not know its own outputs are wrong).

---

## 8. Bonus Evaluation

### 8.1 Engineering Maturity

**Repository A — Mid-to-Senior.**

The instincts are senior. Fitting preprocessing on train only and testing it with an assertion that the statistics *differ*. Persisting the fitted preprocessor with the model to eliminate training/serving skew. A `TypeError` shim for an MLflow kwarg rename. A non-root multi-stage Dockerfile with `libgomp1` correctly staged in both layers — that is someone who has debugged a LightGBM import failure inside a slim image. Tests that assert quality floors rather than non-nullity. A multi-seed benchmark command nobody asked for.

The execution is mid-level. Everything was validated against exactly one shape of problem — binary classification, integer labels, default metric — and every deviation from that shape is broken (multiclass), silently degraded (string targets, SMOTE), or fails with a message pointing at the wrong thing.

**Repository B — Mid-Level with Senior vocabulary.**

B knows the patterns and names them correctly: Factory, Registry, Strategy, layered architecture, dependency injection. The scaffolding is more sophisticated than A's, and `extends:` config inheritance is an idea neither specification requested and that a senior engineer would be pleased to have thought of.

But it is scaffolding that was never load-tested against reality. Four critical defects — a dead safeguard, an inverted comparator, an inert seed, a cleaner that mutates the target — share one root cause: **nothing was checked against a known-correct answer.** A senior engineer seeing 1.000 accuracy on Titanic stops everything and finds the leak within minutes. B's pipeline printed it, declared success, and the report was committed.

The distinction is not intelligence. It is the habit of assuming you are wrong and going looking.

### 8.2 Technical Debt

**Repository A — Medium.**

Roughly 100 lines of pure dead code: `features/feature_selection.py` (entire module), `cross_validation/cv.py` (42 lines, imported but never called), `timer`, `default_params`, `supports_proba`, `ModelError`, and two dead seed lines. Five dead config fields. Four modules with docstrings asserting guarantees the code does not provide.

*Future risks:* the multiclass landmine sits in two separate files and will resurface; leakage safety is enforced by list ordering in `PIPELINE_STAGES`, so a single reorder silently destroys it with no test to catch it; the base/subclass `build()` signature mismatch means the ABC cannot actually be used as an interface; import-time logging configuration will block any attempt to make log destinations configurable.

**Repository B — High.**

Roughly 200 lines of dead code including two entire modules — `features/imbalance.py` (90 lines, zero call sites, with `imbalanced-learn` as a declared dependency solely for it) and `models/regressors.py` (a 56-line no-op whose docstring claims 8 wrappers). Seven dead config fields.

*Future risks:* fourteen error-discarding `except` clauses, each a pre-dug hiding place for the next defect — B-1 demonstrates this is not theoretical; a config layer that silently swallows unknown keys means every feature added from here can be misconfigured without a single error; all dependencies unbounded `>=`, with `cleaner.py:160` set to become a **silent no-op** under pandas 3.0 copy-on-write while still reporting outliers as handled, and `SVC(probability=True)` already warning ahead of removal in sklearn 1.11; ~15 function-local imports that defeat static analysis when the graph most needs auditing.

### 8.3 Extensibility

**Repository A — Yes, with a ceiling.**

Adding a model is a single `MODEL_REGISTRY["x"] = Wrapper()` line touching no pipeline code, and that genuinely works. The surface is small enough to hold in your head. But adding a *stage* means editing a hardcoded tuple list, `run_pipeline(stages=[...])` has no dependency resolution, and the documented extension interface does not match the real one. A team would need to restructure by roughly year two — but they would be able to see what they were restructuring.

**Repository B — Better on paper, riskier in practice.**

The factory, task-tagged registry, per-stage toggles and config inheritance are genuine multi-year primitives, and A has no equivalent to any of them. A team of eight could share a base config and specialize per-project on day one.

Against that: a config layer that silently discards unknown keys means every feature added over those years can be misconfigured with no error surface; fourteen silent excepts mean failures accumulate invisibly; and the absence of leakage and determinism tests means correctness regressions ship green. You would build faster on B for six months and debug longer for the following thirty.

### 8.4 Open Source Quality

**Neither is acceptable as a public GitHub template today.**

**Repository A blocks on:** multiclass being impossible (a whole task category the README claims to support); a healthcheck that lies to orchestrators; CI that cannot run while the README displays a CI badge; three of five bundled configs referencing datasets that do not exist; and `docs/extensibility.md` documenting a wrapper interface that isn't in the code, so following the docs produces a silently broken extension.

**Repository B blocks harder on:** **no `LICENSE` file at all** — a hard legal blocker before a line of code is read; a pickle RCE reachable from an unauthenticated request body; a flagship demo that ships a target-leaked model reporting 1.000 and commits the artifact; a regression comparator that promotes the worst model; and an integration test that recursively deletes directories in the developer's working tree.

**Both block on:** neither repository is under version control. `git log` fails in both. For anything described as a production-ready framework, that alone is disqualifying.

A is roughly a week from being a credible public template. B is three to four, and must start with a `LICENSE` and a `git init`.

### 8.5 Innovation

Both went beyond their specifications, and B did so more.

**Repository A contributed:**
- A `benchmark` CLI command running the pipeline across multiple seeds and reporting metric variance — genuinely thoughtful and rare in frameworks this size.
- Persisting the fitted preprocessor *with* the model as one bundle — the correct structural answer to training/serving skew.
- A version-compatibility shim for the MLflow 2.x→3.x kwarg rename.
- Leaderboard output as both CSV and PNG.

**Repository B contributed:**
- **YAML `extends:` config inheritance** — the single best idea in either repository. Neither plan requested it, and it is exactly what a team sharing a base configuration needs.
- **Per-stage pipeline toggles** (`pipeline: {eda: false, tune: true, ...}`) — real operational flexibility for iterating on one stage without paying for the others.
- A `py.typed` marker and `__main__.py` for `python -m mlforge`.
- A `Makefile` for common developer tasks.
- **A structured `pipeline_report.json`** capturing detection, validation, cleaning, split, features, results and artifacts in one file — a better observability primitive than anything in A.

B is the more inventive repository. That is worth stating plainly, and it is why the final gap is 14 points rather than 30.

### 8.6 Missing Production Features

**Both repositories lack:**

| Feature | Notes |
|---|---|
| Authentication / authorization | Neither API has any |
| Rate limiting | Neither |
| Request size caps | A has `min_length` but no `max_length`; B has neither |
| Structured (JSON) logging | A's module is titled "Structured logging setup" and emits plain text |
| Prometheus `/metrics` | Neither |
| Data / model drift detection | Neither |
| Model versioning with rollback | A's `registry.json` "best" is really "last written"; B has timestamped IDs but no promotion concept |
| Graceful MLflow degradation | Both hard-`import mlflow` and crash if absent |
| Dependency pinning by hash | Neither; B is entirely unbounded `>=` |
| Working multiclass support | A crashes; B silently explains one class |
| Calibration / learning curves | Neither |
| `SECURITY.md`, dependency scanning | Neither |
| Version control | **Neither repository is a git repo** |

**A specifically lacks:** batch inference, async inference, an `/explain` endpoint, target label encoding, feature selection (despite two config fields advertising it).

**B specifically lacks:** HPO pruning, a `LICENSE`, `CONTRIBUTING.md`, any config validation, a non-root container user, and a working leakage guard.

---

## 9. Comparative Analysis

### 9.1 Architecture

A is procedural and shallow; B is layered and pattern-rich. B's model layer is the better abstraction without qualification — a real ABC with a validating factory and task tags beats A's dict of wrappers with unannotated methods and a base signature its subclasses don't honour.

But B pays 2.25× the source lines for a comparable feature set, and roughly 150 of those lines are modules nothing imports. A abandoned its planned abstractions and is better for it. B built all of its and left one layer entirely unwired while its config file still advertises the feature. Applying the rubric's instruction to penalize overengineering: **B's declared architecture exceeds its delivered architecture, and the gap between them is exactly where the defects live.**

### 9.2 Developer Experience

B is meaningfully nicer to *start* with: a `Makefile`, `extends:` configs, stage toggles, a 191-line CLI reference, and a suite that returns in 90 seconds rather than 224.

B is worse to *trust*. A config typo is silently discarded. A CLI error dumps a raw traceback because there is no top-level handler. Running the test suite deletes directories in your working tree.

A gives clearer failures inside the library — seven named exception types, each mapped sensibly — but its single worst message, `"All models failed — see logs for details"` emitted when every model trained successfully and the *scorer* crashed, will cost someone a full day.

### 9.3 Engineering Decisions

The sharpest divergence is **error philosophy**, and it is not a matter of taste.

A has 8 `except Exception` clauses, each individually defensible on audit, and 7 named exception types. B has 49 excepts, 14 discarding the error entirely, and no exception hierarchy at all.

B's blanket except is the mechanism that hid a one-character bug in its central safety feature for the entire life of the repository. Its `debug`-level swallowing means an MLflow run that logged nothing is indistinguishable from success. Its `{"error": ...}` dicts mean a completely failed explainability stage still yields a "successful" run report.

A's polarity is correct: catch narrowly in the library, let the unexpected surface. B's is inverted: internals swallow everything while the user-facing CLI catches nothing.

### 9.4 Configuration

B has the better system and the worse guarantees.

Inheritance and per-stage toggles are things A simply does not have, and they matter for team scale. But Pydantic `Literal` enums catch a class of error that B's `if k in cls.__dataclass_fields__` filter silently swallows — and B's own test suite demonstrates the failure mode live, passing a field that is silently dropped.

A configuration system's job is to fail loudly on bad input. A's does, partially. B's does not, at all.

### 9.5 Maintainability

A is smaller, flatter, and every file fits in your head. B is larger with more dead weight, but better separated by concern and better annotated (`py.typed`, 68% return annotations).

The deciding factor is the test suites. B has 83 tests and 1,140 lines — but zero cover leakage, zero cover determinism, its regression test uses one model so the comparator inversion never runs, its three tracking tests assert nothing, and its tuning test is satisfied by an empty dict.

A has 45 tests that *catch things*: a leakage test comparing train-fit against full-fit scaler statistics, quality floors, and a determinism check that re-runs the entire pipeline.

**B's suite is larger and greener. A's is load-bearing.** Test count is not test value, and B's four critical defects are the proof.

### 9.6 Scalability

Both are single-node and in-memory (`pd.read_csv`). Neither has distributed training, out-of-core loading, or async inference.

B's `extends:` inheritance and stage toggles scale better *organizationally* — a team of eight can share a base config and specialize. A's flat configs will duplicate as the team grows.

Offsetting that: B caps regression HPO at 2-fold CV regardless of configuration, so its tuning decisions get noisier exactly as datasets become more valuable — and it will never tell you.

### 9.7 Deployment

A ships a non-root container and correctly stages `libgomp1` in both build and runtime layers. Its healthcheck is worthless and its build context is 2 GB.

B ships a richer API and a healthcheck with a proper `--start-period`, then runs it as root, with an unsanitized path flowing into `joblib.load`, and a `Dict[str, Any]` request body that validates nothing.

A's problems are operational annoyances. B's are a security incident.

### 9.8 Testing

Covered in §9.5. The structural summary: B invested in test *architecture* (unit/integration/pipeline separation, parameterization, speed); A invested in test *semantics* (assertions that would fail if the thing they name broke). The correct answer is both. Given one, the second is worth more — and the empirical evidence is that B's four critical defects all shipped through a green 83-test suite.

### 9.9 Documentation

B writes more and writes it better. `cli-reference.md` and `serving.md` are the strongest documents in either repository.

A writes less but ships `LICENSE`, `CONTRIBUTING.md` and a real `.ipynb`.

Both suffer documentation drift, and B's is more dangerous because its false claims are *load-bearing*: `engine.py` says "leak-proof" (§3 disproves it), `utils.py` claims to seed four libraries it does not touch (§5 B-3 disproves it), `regressors.py` claims 8 wrappers where there is 1.

A confidently wrong docstring is worse than no docstring, and both repositories have them.

### 9.10 Overall Engineering Philosophy

**A optimizes for the thing being correct, and is under-designed.**

**B optimizes for the design being correct, and is under-verified.**

If you asked each to add a ninth model, B would be faster and cleaner. If you asked each whether the number it just printed is *true*, only A has machinery that would tell you — and A's own 0.916, sitting where B's 1.000 sits, is the evidence.

---

## 10. Final Verdict

### 10.1 Which would you merge into production today?

**Neither unconditionally — but A with roughly a week of work, B with three to four.**

**A's path to merge (~15 lines of change plus tests):**
1. `roc_auc_score(..., multi_class="ovr", average="weighted")` when `n_classes > 2`, in both `optuna_tuner.py:33` and `explainer.py:83` — 2 lines, unblocks an entire task category.
2. Return 503 from `/health` when the model is absent — 1 line, prevents routing traffic to a dead container.
3. `mv docker/.dockerignore .` — one command, drops 2 GB from every build.
4. Validate `tuning.scoring` against the known-metric constants at config load — ~5 lines, converts a mystery failure into a startup error.
5. Wrap SMOTE in an `imblearn.pipeline.Pipeline` inside the CV loop — the dependency is already installed.

**B's path to merge (architectural):**
1. Fix `ngroups()` → `ngroups` and remove the blanket except that hid it.
2. Respect metric direction in best-model selection, plus the multi-model regression test that should have caught it.
3. Move `_stage_clean` after `_stage_split` and fit on train only — and exclude the target from the numeric column set.
4. Thread `cfg.seed` through `ModelFactory.create`, every search space, and the Optuna sampler.
5. Whitelist `model_id` against `store.list_models()` before it reaches the filesystem.
6. Add `USER` to the Dockerfile; validate `/predict` input against `metadata.feature_names`.
7. Add regression tests for every one of the above, since the current suite catches none of them.

### 10.2 Which would you recommend as an open-source ML engineering template?

**Repository A, after fixes.**

B is disqualified before the code is read: **there is no LICENSE file.** Behind that sit a request-body RCE, a container running as root, and a headline demo that reports a target-leaked model as a perfect 1.000 with the artifact committed to the repo.

A is also not ready — its CI cannot run, three bundled configs point at missing datasets, its README shows a badge for a workflow GitHub will never see, and its extensibility docs describe an interface that doesn't exist. But every one of those is mechanical.

Both must first be placed under version control.

### 10.3 Which would scale better over the next three years?

**Genuinely contested. B on architecture, A on trustworthiness.**

B's config inheritance, per-stage toggles, factory pattern and task-tagged registry are exactly the primitives a growing team needs, and A has no equivalent to any of them. On a purely structural reading, B wins this question.

But B's config layer silently discards unknown keys, so every feature added over those three years can be misconfigured with no error. Its 14 error-discarding excepts are 14 pre-dug hiding places for the next defect — and B-1 proves that is not hypothetical. Its suite would ship a correctness regression green.

**Verdict: B's skeleton, A's discipline.** Forced to inherit one, I take A. A small correct system grows. A large system with an inert seed and a dead safety check accumulates silent wrongness, and silent wrongness in ML compounds — every downstream decision inherits it, and nothing crashes to tell you.

### 10.4 Which would require fewer engineering changes before deployment?

**Repository A, clearly.**

A's critical defects are 2 lines for multiclass, 1 line for the healthcheck, and one `mv` — roughly 15 lines total.

B's are architectural: reordering pipeline stages, threading a seed through every factory and search space, correcting metric-direction logic, hardening a deserialization path, and adding input validation. Plus the entire body of tests that would have caught them, all of which is missing.

### 10.5 If you had to hire one of the two models as an ML Engineer?

**Repository A's author — Kimi K3.**

This is not about polish, and the reasoning deserves precision, because B is the more impressive repository in several respects: better abstractions, better documentation, better test structure, a faster suite, and more original ideas. `extends:` config inheritance is the best single idea across both codebases.

I would hire A because of one behavior.

Both engineers ran their framework on Titanic. **A's produced 0.916 and shipped it. B's produced 1.000 on every metric simultaneously — and shipped that too, committing the report file to the repository.**

A perfect score on Titanic is not a good result. It is a bug report. It means the target is in the feature set. Every ML engineer learns this in their first year, and it is the single most reliable signal that something has gone wrong.

B built a leakage detector, which shows it understood the risk. Then it wrote `ngroups()` instead of `ngroups`, wrapped it in `except Exception: continue`, wrote 83 tests that never exercised it, ran the pipeline, saw a perfect score, and did not stop. That sequence — the safeguard, the swallowed error, the unverified test, the un-questioned impossible result — is a coherent portrait of an engineer who trusts their design more than their output.

A's work is less elegant and carries a comparably serious bug of its own: multiclass classification is entirely broken. But A wrote a test asserting that train-fit and full-fit scaler statistics **differ**, and a determinism test that re-runs the whole pipeline and compares floats. Those are tests written by someone who assumed they were wrong and went looking for the evidence.

In ML engineering — where the failure mode is a plausible number rather than a stack trace — that instinct *is* the job.

**Hire A. Recruit B's ideas.** The config inheritance, the stage toggles, the structured run report and the model factory all belong in whatever gets built next.

---

## 11. Appendix — Reproduction Commands

All findings in this report are reproducible from the consolidated folder.

```bash
cd /home/azureuser/AutoML_Comparison
```

### A.1 Test suites

```bash
cd kimi-k3 && ./venv/bin/python -m pytest tests/ -q     # 45 passed, ~224s
cd glm-5.2 && ./venv/bin/python -m pytest tests/ -q     # 83 passed, ~90s
```

### A.2 End-to-end training (the decisive comparison)

```bash
cd kimi-k3 && ./venv/bin/python -m automl.cli.main train --config configs/titanic.yaml
# → Dropping ID/leakage columns: ['alive']
# → roc_auc 0.9161

cd glm-5.2 && ./venv/bin/python -m mlforge train --config configs/examples/titanic.yaml
# → 1.0000 on all six metrics
```

### A.3 The `alive` leakage column

```bash
cd glm-5.2 && ./venv/bin/python -c "
import pandas as pd
d = pd.read_csv('datasets/titanic.csv')
print(pd.crosstab(d['alive'], d['survived']))"
```

### A.4 B's leakage detector is dead

```bash
cd glm-5.2 && ./venv/bin/python -c "
import pandas as pd
from mlforge.data.validator import DataValidator
df = pd.read_csv('datasets/titanic.csv')
g = df.groupby('alive', dropna=False)['survived']
print('ngroups is a', type(g.ngroups).__name__)
try: g.ngroups()
except Exception as e: print('ngroups() raises:', type(e).__name__, e)
rep = DataValidator().validate(df, target='survived')
print('leakage issues:', [i.category for i in rep.issues if i.category == 'leakage_risk'])
print('all issues:   ', [i.category for i in rep.issues])"
```

### A.5 B selects the worst regression model

Build a linear dataset, configure `random_forest` and `linear_regression`, run `mlforge train`.
Observed: `linear_regression` rmse 0.340 / r² 0.992 vs `random_forest` rmse 0.916 / r² 0.939 — and `random_forest` is selected as best.

### A.6 B's seed is inert

Run the same config twice, changing only `seed: 42` → `seed: 999`.
Observed: `rmse = 0.9158186647481046` in both runs, bit-identical.

### A.7 A's multiclass failure

Build a 3-class dataset, run `automl train` with tuning enabled (the default).
Observed: `PipelineError: All models failed — see logs for details`.

### A.8 A's health endpoint

```bash
cd kimi-k3 && ./venv/bin/python -c "
from fastapi.testclient import TestClient
from automl.api.server import create_app
c = TestClient(create_app(model_path='/nonexistent.joblib'))
r = c.get('/health')
print('status:', r.status_code, '| body:', r.json())"
# → status: 200 | body: {'status': 'model_not_loaded', ...}
```

### A.9 B's path traversal

```bash
./venv/bin/python -c "
from pathlib import Path
print(Path('models') / '../../../tmp/evil')
print((Path('models') / '../../../tmp/evil').resolve())"
# → /home/tmp/evil  (escapes the model directory)
```

---

## Closing Note on Method

Both repositories present well. Both have green test suites, working CLIs, Docker images, and confident READMEs. A reviewer working from documentation and `pytest` output alone would plausibly rank Repository B higher — it has more code, more tests, more docs, and more design patterns.

The ranking inverts only under execution, and specifically under the question: *is the number it printed true?*

That question took one command to ask and is the entire distance between these two scores. It is also the question that any evaluation of AI-generated engineering work must ask, because plausible-looking code with a plausible-looking test suite producing a plausible-looking number is precisely the artifact these systems are best at producing.

Neither repository is production-ready. One of them knows when it is wrong.

---

*Every claim marked ✅ in this report was reproduced by direct execution against the code as committed. Scores reflect observable evidence only. Prose quality, README confidence and commit hygiene were explicitly excluded from scoring.*
