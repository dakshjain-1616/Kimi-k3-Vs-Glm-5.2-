---
title: "Kimi K3 vs GLM 5.2: Benchmarking Frontier Models on Production ML Engineering"
description: "We gave two frontier models the same brief — build a production-ready ML automation framework — then reviewed both as competing open-source projects. Both shipped working systems with green test suites. Executing the code told a different story than reading it."
keywords: "AI engineering, ML engineering, machine learning framework, production ML, ML automation, AI infrastructure, model comparison, Kimi K3, GLM 5.2, open source LLM, AI benchmark, production AI, data leakage, reproducibility, MLOps"
author: "NEO Engineering"
date: 2026-07-20
reading_time: "18 min"
---

# Kimi K3 vs GLM 5.2: Benchmarking Frontier Models on Production ML Engineering

### Two AI-generated AutoML frameworks, one rubric, and what test-suite-based evaluation systematically fails to catch

---

> ### Executive Summary
>
> We gave **Kimi K3** and **GLM 5.2** equivalent briefs — build a production-ready ML automation framework covering validation through deployment — using NEO's BYOK feature, then reviewed both artifacts as if they were competing open-source projects submitted for production use.
>
> **Both models shipped working software.** Both packages install, run end-to-end on a real dataset, expose a FastAPI service, build a Docker image, and pass their own test suites — 45/45 for Kimi K3, 83/83 for GLM 5.2.
>
> **Static review favored the larger artifact.** GLM 5.2 produced 2.25× the source code, 1.9× the tests, better documentation, a stronger model-layer abstraction, and config inheritance neither brief requested.
>
> **Execution inverted the ranking.** GLM 5.2's flagship example reports `1.000` on all six classification metrics because a target-proxy column reaches the model — its leakage detector contains a one-character bug that a broad `except Exception` has silenced since the file was written. Its regression comparator maximizes RMSE, selecting the worst model. Its `seed` field has no effect on output.
>
> **Final scores: Kimi K3 68/100, GLM 5.2 54/100.** Neither is production-ready. The 14-point gap comes almost entirely from three categories that cannot be scored without running the code.
>
> **Caveat that matters:** this is n=1 per model. It characterizes two artifacts, not two models. See [Limitations](#12-limitations).

---

## 1. The evaluation gap

Ask an AI engineering team what they use frontier models for and you will hear some version of: *scaffold this service, migrate this module, build the first version of this pipeline.* Multi-file, multi-hour, architecturally consequential work.

Now ask how they decide which model to use for it. The honest answer is usually vibes, a leaderboard measuring something else, or whatever their tooling defaulted to.

That gap has become expensive. In 2026, model choice is a live per-project decision rather than a vendor lock-in — NEO's **BYOK (Bring Your Own Key)** support means you supply your own provider key and route any task to any model you have access to. Which raises an obvious question that the existing benchmark ecosystem does not answer:

**For long-horizon engineering work, does the choice of model actually change the outcome — and if so, along which axes?**

This case study is one attempt to answer that with evidence rather than impressions.

### 1.1 Why existing evaluations are insufficient

Code-generation benchmarks measure real things. They just don't measure this.

| Benchmark | Unit of work | What it measures | What it cannot see |
|---|---|---|---|
| **HumanEval / MBPP** | Single function | Functional correctness against hidden tests | Architecture, cross-module design, anything longer than a docstring |
| **SWE-bench** | Patch to an existing repo | Can the model make a failing test pass in a mature codebase | Greenfield design; whether the *tests themselves* check the right things |
| **LiveCodeBench** | Competitive problem | Algorithmic reasoning under contamination controls | Production concerns entirely — deployment, config, observability |
| **Agentic tool-use suites** | Task completion | Whether the loop terminates successfully | Whether the artifact it produced is *correct in ways nothing asserted* |

Every one of these shares a structural assumption: **correctness is defined by a test that already exists.**

That assumption breaks precisely where ML engineering lives. The characteristic failure of an ML pipeline is not an exception — it's a plausible number that is quietly wrong. Data leakage doesn't raise. A model selected on an inverted metric doesn't crash. A seed that silently does nothing produces output that looks perfectly reproducible until someone tries to reproduce it on different hardware.

> **Engineering Note — The verification asymmetry**
>
> In most software, a bug eventually announces itself: a 500, a stack trace, a failed assertion. In ML systems, a bug frequently announces itself as *slightly better metrics*, which is the one signal nobody investigates.
>
> This inverts the economics of review. Reading the code is not sufficient; the code can be entirely reasonable and the output still meaningless. You have to run it and interrogate what comes out.

If a model writes both the implementation and the tests — as it does in any realistic agentic workflow — then a green suite tells you the model was internally consistent. It tells you nothing about whether the system is correct. Those are different properties, and the distance between them is where this benchmark lives.

### 1.2 Why we designed this one

We wanted a task with four properties:

1. **Long-horizon and multi-file** — enough surface for architectural decisions to matter.
2. **Verifiable end-to-end** — it must produce an output we can check against reality.
3. **Rich in silent-failure modes** — the interesting failures should be quiet ones.
4. **Familiar enough to score fairly** — the reviewer must know what good looks like.

A **production ML automation framework** hits all four. It spans data validation, EDA, feature engineering, model training, hyperparameter optimization, evaluation, explainability, experiment tracking, persistence, serving and deployment. It has an unambiguous ground truth at the end: run it on a known dataset and see whether the numbers are believable.

And critically, it is dense with traps that no test suite written by the same author will catch — because catching them requires knowing they exist.

---

## 2. Benchmark design

### 2.1 The task

Both models received equivalent briefs: build a complete, modular, production-ready ML automation framework for structured/tabular data, automating the full workflow from data validation through deployment. Both were expected to produce an installable package, a CLI, a REST API, a Docker image, tests, documentation and worked examples.

Each model produced its own implementation plan before writing code. Those plans, preserved in both repositories at `plans/plan.md`, confirm the briefs were scoped equivalently:

**Kimi K3** (`automl`):
> "Build a complete, production-ready ML Automation Framework from scratch — a modular, extensible, well-tested Python package that automates the entire ML workflow on structured/tabular data: data validation → EDA → feature engineering → model training → hyperparameter tuning → evaluation → explainability → persistence → inference → deployment."

**GLM 5.2** (`mlforge`):
> "Build a complete, modular, production-ready ML automation framework (`mlforge`) that takes any structured/tabular dataset and automatically performs the full ML workflow... Prioritize maintainability, extensibility, modularity, reproducibility, and developer experience."

Both independently selected the same core stack — scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, MLflow, FastAPI, Click, Docker — which removes library choice as a confound.

### 2.2 Environment

| Parameter | Value |
|---|---|
| Platform | Linux 6.17 (Azure VM) |
| Python | 3.12 |
| Isolation | Separate virtualenv per repository |
| Orchestration | NEO, BYOK routing |
| Dataset (shared) | seaborn Titanic — 891 rows, 15 columns |
| Supplementary | Synthetic linear regression (n=400), synthetic 3-class (n=450) |
| Review date | July 2026 |

### 2.3 Scoring rubric

100 points across 14 categories. Weights reflect production impact, not effort.

| Category | Points | Primary question |
|---|---:|---|
| Repository Architecture | 10 | Does the structure support change without rewrites? |
| Configuration & Reproducibility | 10 | Can a colleague reproduce a result from config alone? |
| Data Pipeline | 10 | Is leakage structurally prevented? |
| Training Pipeline | 10 | Is model selection methodologically sound? |
| Evaluation | 10 | Are the reported numbers trustworthy and complete? |
| Deployment | 10 | Would this survive contact with an orchestrator? |
| Project Organization | 5 | Can a new engineer find things? |
| Hyperparameter Optimization | 5 | Is the search efficient and correctly scoped? |
| Explainability | 5 | Are explanations correct and honest about their method? |
| Experiment Tracking | 5 | Is the run record complete and accurate? |
| Testing | 5 | Would the tests catch a real regression? |
| Documentation | 5 | Does it match the code? |
| Code Quality | 5 | Would you review a PR against this? |
| Production Readiness | 5 | Logging, error handling, robustness |

**Explicitly excluded from scoring:** prose quality, README confidence, commit message hygiene, and volume of any kind. Lines of code and test count are reported as observations, never as merit.

---

## 3. Methodology

Review proceeded in four passes, deliberately ordered so that impressions formed before execution could be measured against it.

```
Pass 1 — Structural        file trees, LOC, dependency manifests, packaging
     ↓
Pass 2 — Source reading    module-by-module; trace orchestration path in pipeline.py
     ↓                     particular attention to stage ordering
Pass 3 — Execution         run both test suites; run both CLIs end-to-end
     ↓                     record runtimes and outputs
Pass 4 — Adversarial       purpose-built scripts to falsify each critical claim
                           independently of the source that suggested it
```

Pass 4 is the one that matters. Every finding reported below was re-derived by executing code, not by reading it. Where a claim originated from source inspection, it was confirmed by constructing a dataset that would expose it — a linear dataset to test regression model selection, a 3-class dataset to test multiclass support, a seed-variation run to test reproducibility, and direct calls into each validator to test leakage detection.

We report objective and subjective findings separately, because they carry different evidentiary weight.

---

## 4. Objective results

These are measurements. Any reviewer running the same commands on comparable hardware should reproduce them within noise.

### 4.1 Build and execution

| Metric | Kimi K3 | GLM 5.2 |
|---|---|---|
| `pip install -e .` | ✅ Success | ✅ Success |
| Package import | ✅ `automl` | ✅ `mlforge` |
| Test suite result | ✅ 45 / 45 passed | ✅ 83 / 83 passed |
| Test suite runtime | 223.8 s | 89.7 s |
| CLI `--help` | ✅ 9 subcommands | ✅ 9 subcommands |
| End-to-end `train` (Titanic) | ✅ 88 s | ✅ 118 s |
| Artifacts produced | Model, plots, leaderboard, EDA, SHAP, reports | Model, plots, eval JSONs, SHAP, run report |
| FastAPI server | ✅ Starts, serves | ✅ Starts, serves |
| Dockerfile | ✅ Multi-stage | ✅ Multi-stage |

**Both models cleared the functional bar.** This deserves emphasis before any criticism: two independent frontier models each produced a multi-thousand-line, multi-module Python system that installs, runs, trains real models, serves predictions over HTTP and containerizes — from a single brief. That result would have been implausible eighteen months ago.

### 4.2 Repository metrics

| Metric | Kimi K3 | GLM 5.2 |
|---|---:|---:|
| Source LOC | 2,562 | 5,761 |
| Test LOC | 588 | 1,140 |
| Test count | 45 | 83 |
| Largest module | 348 lines | 592 lines |
| Modules / subpackages | 15 | 11 layers |
| Documentation LOC | 700 | 1,063 |
| README LOC | 108 | 266 |
| Models supported | 9 | 9 |
| `except` clauses | 11 | 49 |
| — of which discard the error | 1 | 14 |

> **Important Observation**
>
> LOC is reported, not rewarded. GLM 5.2 wrote 2.25× the source for a comparable feature surface — but roughly 150 of those lines are modules nothing imports (`features/imbalance.py`, 90 lines, zero call sites; `models/regressors.py`, a 56-line no-op whose docstring claims eight wrappers). Volume is only an asset when it is load-bearing.

### 4.3 Reported model performance — Titanic

This is the measurement that reframed the entire review.

| | Kimi K3 | GLM 5.2 |
|---|---:|---:|
| Accuracy | 0.8305 | **1.0000** |
| Precision | 0.9143 | **1.0000** |
| Recall | 0.6531 | **1.0000** |
| F1 | 0.7619 | **1.0000** |
| ROC-AUC | 0.9161 | **1.0000** |
| PR-AUC | 0.8996 | **1.0000** |

Titanic survival has no perfect predictor. Published results cluster around 0.80–0.85 accuracy because the available features do not contain more signal than that. Kimi K3's 0.83 accuracy / 0.92 ROC-AUC is a normal, defensible result. Six metrics at exactly 1.000 is not a result — it is a symptom, and §6 diagnoses it.

---

## 5. Subjective engineering review

Everything below is expert judgment against the rubric. It is defensible and evidence-linked, but it is judgment, and a different qualified reviewer could reasonably shift individual scores by a point.

### 5.1 Where GLM 5.2 is stronger

GLM 5.2 wrote the more architecturally ambitious system, and several decisions are ones we would defend in a design review.

**A genuinely excellent model layer.** The strongest single component across both codebases: a typed `ModelWrapper` ABC providing a uniform surface over scikit-learn, XGBoost, LightGBM and CatBoost, a registry tagging each model with supported task types, and a factory that validates task compatibility before instantiation.

*Why this matters:* the alternative — conditional branching on model name at every call site — means adding a tenth model requires touching every branch, and the compiler cannot tell you when you missed one. Centralizing the variation behind one interface converts a diffuse, silent maintenance cost into a single explicit registration. That is the entire practical argument for the pattern, and GLM 5.2 executed it cleanly.

**YAML config inheritance.** Neither brief requested this:

```yaml
extends: ../classification.yaml

data:
  path: datasets/titanic.csv
  target: survived
```

*Why this matters:* without inheritance, ten experiment configs means ten copies of every shared setting, and a change to a shared default requires ten synchronized edits — the classic setup for configuration drift, where experiments silently stop being comparable. Inheritance makes the shared baseline a single artifact and each experiment a readable delta. For a team running many variants, this is the difference between configs you can diff and configs you must audit.

**Per-stage pipeline toggles.**

```yaml
pipeline:
  validate: true
  eda: false        # already reviewed; skip the 30s
  tune: true
  explain: false
```

*Why this matters:* the inner loop of ML work is iterating on one stage. Paying the full pipeline cost to change one thing is the single largest tax on iteration speed, and this removes it declaratively rather than by commenting out code.

**Correct feature-engineering construction.** Encoding, scaling and selection are composed into a real scikit-learn `Pipeline` + `ColumnTransformer` and fit on the training split only.

*Why this matters:* this makes leakage prevention **structural rather than procedural**. The `Pipeline` contract enforces that `transform` on test cannot re-fit — the guarantee is held by the framework, not by the ordering of statements. This is architecturally the stronger approach, and it is worth noting that GLM 5.2 got the harder half of this right. (§6.3 covers where the other half went wrong.)

**Superior developer-facing infrastructure.** CI in `.github/workflows/` where GitHub actually reads it. `.dockerignore` at the build context root where Docker actually honors it. A Docker `HEALTHCHECK` with `--start-period`, so a slow model load isn't counted as failure. A `py.typed` marker exporting type information to consumers. A `Makefile`. `__main__.py` enabling `python -m mlforge`.

**Better documentation** — 1,063 lines including a 191-line CLI reference and a 169-line serving guide, the two strongest individual documents produced in this benchmark.

**A structured run report.** Every run emits `pipeline_report.json` capturing detection, validation, cleaning, split, feature metadata, per-model results and artifact paths in one file. *Why this matters:* a machine-readable run record is what makes runs diffable and post-hoc debuggable. Kimi K3 has no equivalent.

**A better-organized, faster test suite** — 83 tests in a `unit/` / `integration/` / `pipeline/` tree, running 2.5× faster, with all nine models parameterized across both task types.

### 5.2 Where Kimi K3 is stronger

Kimi K3 wrote the smaller, more conservative system and spent its effort on correctness properties.

**Leakage prevention with a test that would catch its own regression.**

```python
def test_preprocessor_fit_on_train_only(...):
    # train-only scaler means must DIFFER from a full-data fit
    assert not np.allclose(train_fit_means, full_fit_means)
```

*Why this matters:* most tests assert that something happened. This asserts that a specific invisible failure mode is *absent*, by checking a property that only holds if the fit boundary was respected. It is a test that would fail if someone reordered two lines six months from now — which is the only kind of test that pays for itself.

**Reproducibility that survives verification.** One seed threads through splits, model constructors, CV splitters, the Optuna sampler, SHAP background sampling and permutation importance — and a test re-runs the entire pipeline end to end and compares every float.

**Serving-skew prevention by construction.** The fitted preprocessor is persisted *with* the model as a single bundle.

*Why this matters:* training/serving skew — where inference applies different preprocessing than training did — is among the most common and hardest-to-diagnose production ML failures, because the model appears healthy while its inputs are silently wrong. Persisting the transformer with the estimator makes the failure structurally impossible rather than a matter of discipline.

**Hyperparameter optimization with working pruning.**

```python
trial.report(np.mean(scores), step=len(scores))
if trial.should_prune():
    raise optuna.TrialPruned()
...
pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
```

*Why this matters:* without pruning, every trial pays full cross-validation cost regardless of how badly it is performing after fold one. Reporting intermediate values per fold lets the sampler abandon hopeless configurations early — typically a large reduction in wall-clock for the same search quality. GLM 5.2 has no pruning at all: no `Pruner`, no `trial.report()`, no `should_prune()` anywhere in its tuning module.

**MLflow integration that shows production scar tissue.**

```python
try:
    mlflow.sklearn.log_model(model, artifact_path=path)
except TypeError:                    # MLflow 3.x renamed this kwarg
    mlflow.sklearn.log_model(model, name=path)
```

Plus 500-character value truncation and 100-key chunking — both defenses against MLflow's documented parameter limits. These are edges you handle only after hitting them.

**Container hygiene.** Multi-stage build, **non-root `USER`**, and `libgomp1` installed in both build and runtime stages so LightGBM and XGBoost actually import inside a slim image. *Why this matters:* the OpenMP runtime dependency is a classic slim-image failure that surfaces only at import time in the deployed container — long after CI passed.

**A multi-seed benchmark command** that runs the pipeline across seeds and reports metric variance — the correct tool for deciding whether a small improvement is real or noise.

**Repository essentials** GLM 5.2 omitted: `LICENSE`, `CONTRIBUTING.md`, and a real Jupyter notebook.

---

## 6. What only execution surfaced

Five findings, each reproduced independently. Each teaches something transferable.

### 6.1 The perfect score

The seaborn Titanic dataset includes a column named `alive` — the target `survived` re-encoded as `"yes"` / `"no"`. A perfect bijection:

```
survived    0    1
alive
no        549    0
yes         0  342
```

Kimi K3 detected and dropped it:

```
INFO | Dropping ID/leakage columns: ['alive']
```

GLM 5.2 passed it through. Its own committed run report lists it as an active feature:

```json
"boolean_cols": ["adult_male", "alive", "alone"],
"encoders":     { "alive": "onehot", ... }
```

Hence six metrics at 1.000, reported as success, with the artifact committed to the repository.

### 6.2 The one-character bug

The instructive part is that **GLM 5.2 built a leakage detector.** It anticipated the risk. The defense is in the source:

```python
def _check_leakage(self, df, target, report) -> None:
    """Flag columns that perfectly or near-perfectly predict the target."""
    for col in df.columns:
        if col == target:
            continue
        try:
            grouped = df.groupby(col, dropna=False)[target]
            n_groups = grouped.ngroups()        # ← property, invoked as a method
            ...
        except Exception:
            continue                            # ← absorbs the TypeError
```

`ngroups` is a property. Calling it raises `TypeError`, absorbed by the broad handler. Reproduced:

```
type(g.ngroups) = <class 'int'> -> 2
CALLING ngroups() RAISES: TypeError 'int' object is not callable

DataValidator().validate(titanic, target='survived')
  leakage issues found: []
  all issues:           ['duplicate_rows']
```

The detector has never flagged a column on any dataset. Its validation report for the fully-leaked run reads `"passed": true, "n_errors": 0`.

> **Engineering Note — Exception scope is a correctness property**
>
> This is not a style preference. The failure required four things to align:
>
> 1. A one-character typo — trivially made by anyone.
> 2. **A `try` block spanning far more than the operation it was defending**, with a handler broad enough to absorb a programming error alongside the data errors it was written for.
> 3. No test exercising the path — `grep -rn "leak" tests/` returns nothing.
> 4. An impossible output that was not questioned.
>
> Item 2 is the load-bearing one. The comment above the handler says *"non-hashable column values etc. — skip"* — a legitimate concern. But `except Exception` also catches `TypeError`, `AttributeError` and `NameError`: the entire class of bugs that exist in your own code. A handler scoped to `except TypeError` around only the `groupby` call, or better `except (TypeError, ValueError)` with a `logger.warning`, would have made this a five-minute fix on first run.
>
> **Rule of thumb:** an exception handler should be narrow enough that it cannot absorb a bug in the code it wraps. Measured across both repositories: Kimi K3 has 11 `except` clauses, 1 discarding the error. GLM 5.2 has 49, with 14 discarding entirely. The ratio predicted where the silent failures were.

### 6.3 Where "clean before split" is and isn't leakage

This finding is more subtle than it first appears, and it is the most useful thing in the dataset.

**Both** frameworks run a cleaning stage before splitting:

```
Kimi K3:   load → detect → validate → eda → clean → SPLIT → preprocess → compare → evaluate → …
                                              │              └─ imputation, scaling, encoding FIT HERE
                                              └─ drops duplicate rows, ID columns, leakage columns

GLM 5.2:   load → detect → validate → eda → clean → SPLIT → engineer → tune → evaluate → …
                                              │              └─ encoding, scaling, selection FIT HERE
                                              └─ FITS imputation statistics + IQR outlier bounds
```

The naive reading — "pre-split operations are leakage" — is wrong, and would wrongly condemn Kimi K3. The correct test is narrower:

> **Does the operation estimate parameters from the data?**
>
> - **Dropping a column** because it is constant, an ID, or a target proxy → a *schema* decision. Uses data, learns no parameters. Mild information flow at worst.
> - **Computing an imputation mean, a median, an IQR bound, or a target encoding** → a *fitted parameter*. If estimated before the split, test-set statistics are baked into training. This is leakage.

Kimi K3's clean stage does the first kind. Its fitted transforms live in `preprocess`, after the split. GLM 5.2's clean stage does the second kind — `DataCleaner.fit` computes imputation means, medians, modes and IQR bounds across every row including test, then the split happens afterward.

The consequence compounds: because the split has not occurred, **the target column is still in the DataFrame**. For regression tasks, GLM 5.2's outlier pass IQR-clips the target variable itself and its missing-value pass imputes it — silently altering the learning problem.

> **Key Takeaway**
>
> GLM 5.2 split its preprocessing across the train/test boundary: the *feature engineering* half is correctly fit on train only inside a `Pipeline`, while the *cleaning* half is fit on everything. A single pipeline correct in one half and leaking in the other is harder to spot than one that is uniformly wrong — the code review passes, the architecture diagram looks right, and only the numbers are off.
>
> The durable fix is structural: put every fitted operation inside one `Pipeline` object fit after the split, so the boundary is enforced by the framework rather than by statement ordering. Kimi K3 gets the right answer via ordering, which works today but is one refactor from breaking, with no test to catch it.

### 6.4 Inverted model selection

GLM 5.2's comparator maximizes its primary metric unconditionally. Its regression metric is RMSE — where lower is better. Verified on a synthetic linear dataset (n=400, y = 3x₁ − 2x₂ + x₃ + ε):

```
random_forest      rmse=0.9158  r2=0.9389
linear_regression  rmse=0.3402  r2=0.9916    ← materially better

Best model: random_forest (score=0.9158)     ← the worse model, selected and persisted
```

Silent, and it poisons the saved artifact.

*Why 83 tests missed it:* the regression integration test runs with exactly one model, so the comparison branch never executes. **A comparator is only exercised by a test with at least two candidates** — the single highest-value missing test in either repository.

### 6.5 Reproducibility that isn't

GLM 5.2 exposes a `seed` field, documents it, and threads it into a `set_seed()` whose docstring claims coverage of NumPy, XGBoost, LightGBM, CatBoost and Optuna. Same data, seed varied:

```
seed: 42   → rmse = 0.9158186647481046
seed: 999  → rmse = 0.9158186647481046
```

Bit-identical. Every model constructor, search space and the Optuna sampler hardcode `42` internally; `cfg.seed` reaches none of them.

> **Engineering Note — Seeding is a plumbing problem, not an API call**
>
> A single global `set_seed()` is necessary and nowhere near sufficient. Every library maintaining independent RNG state needs the seed passed explicitly:
>
> - `train_test_split(random_state=seed)` and every CV splitter
> - Every estimator constructor (`RandomForestClassifier(random_state=seed)`, …)
> - The HPO sampler (`TPESampler(seed=seed)`)
> - Resamplers (`SMOTE(random_state=seed)`)
> - Explainer background sampling and `permutation_importance(random_state=seed)`
>
> **The test is trivial and almost nobody writes it:** run twice with the same seed, assert identical metrics; run twice with different seeds, assert *different* metrics. The second assertion is the one that catches an inert seed, and it is the one that is always missing.
>
> Kimi K3 has the first test and not the second. GLM 5.2 has neither, which is why the field could be decorative without anyone noticing.
>
> A related detail worth internalizing: GLM 5.2 passes CV as a bare integer, so scikit-learn defaults to `shuffle=False`. Deterministic by accident, but on any date-ordered or target-sorted CSV it produces systematically biased fold estimates.

### 6.6 Kimi K3's own failures

Kimi K3 scored higher. It is not close to production-ready, and its defects are equally instructive.

**Multiclass classification is entirely broken.** It calls `roc_auc_score(y_true, y_pred)` without `multi_class`, so any dataset with three or more classes raises inside the tuning objective. Reproduced via CLI on a synthetic 3-class set:

```
PipelineError: All models failed — see logs for details
```

Every model trained successfully. The *scorer* crashed. *Why this compounds:* a per-model `except Exception` collapses N distinct scorer failures into one aggregate message that names the wrong subsystem. Error messages that misattribute the failure are worse than none — they send the reader to the wrong file.

**The health endpoint misreports readiness.**

```
status: 200 | body: {'status': 'model_not_loaded', 'model_path': '/nonexistent.joblib'}
```

The Docker `HEALTHCHECK` asserts only `.status == 200`.

> **Engineering Note — Health endpoints are a contract with your orchestrator**
>
> A liveness/readiness probe is not a log line; it is the input to a scheduling decision. A container reporting 200 with no model loaded will pass Docker health, pass a Kubernetes readiness probe, be added to the service endpoints, receive production traffic and fail every request — while the orchestrator, having been told everything is fine, takes no corrective action.
>
> The rule: **the health endpoint must return non-2xx whenever the service cannot do its job.** If the model is the job, absent model means 503. One line, and it is the difference between a pod that restarts itself and an outage nobody is paged for.

**Build context misconfiguration.** `.dockerignore` sits in `docker/`, but Docker honors it only at the build context root — which is the repository root. The file's contents are correct and entirely inert; a 2.0 GB `venv/` is transmitted to the daemon on every build.

**SMOTE crosses the CV boundary.** Verified by stage tracing: `stage_preprocess` applies SMOTE to `X_train_t`, then `stage_compare` hands that oversampled matrix to the tuner's `StratifiedKFold`. Synthetic points interpolated from a row in fold A appear in fold B, inflating tuning scores.

*The correct construction:* place the resampler inside an `imblearn.pipeline.Pipeline` so it is re-fit within each CV fold. The dependency is already installed. Notably, the docstring directly above this code asserts the opposite behavior — *"applied ONLY to the training folds"* — which is a reminder that a confidently wrong comment is worse than no comment.

**One more from GLM 5.2, for symmetry.** Its regression HPO silently uses 2-fold CV regardless of configuration:

```python
cv = min(cfg.cv_folds, max(2, min(np.unique(y, return_counts=True)[1])))
```

The guard is a correct minimum-class-count check for classification, applied unconditionally to both task types. For a continuous target every value is unique, so the minimum count is 1 and `cv` collapses to 2. Verified: `configured cv_folds = 5 -> actual cv used = 2`. HPO decisions get noisier exactly as datasets become more valuable, and nothing reports it.

---

## 7. Security and deployment posture

Both frameworks expose an HTTP service. Neither is hardened, but the failure classes differ in severity.

| Control | Kimi K3 | GLM 5.2 |
|---|---|---|
| Non-root container user | ✅ `USER appuser` | ❌ Runs as root |
| Healthcheck `--start-period` | ❌ | ✅ |
| Healthcheck semantics correct | ❌ 200 when unhealthy | ✅ |
| Request input validation | ⚠️ Column presence only | ❌ `Dict[str, Any]`, unvalidated |
| Path handling on model load | ✅ Fixed path | ❌ Unsanitized `model_id` |
| Authentication | ❌ | ❌ |
| Rate limiting | ❌ | ❌ |
| Payload size cap | ❌ | ❌ |
| CORS configuration | N/A | ❌ `allow_origins=["*"]` + credentials |

GLM 5.2's most serious issue is a combination of **CWE-22 (path traversal)** and **CWE-502 (deserialization of untrusted data)**. An unsanitized `model_id` from the request body is joined to the model directory and passed to `joblib.load`, which is pickle:

```
Path('models') / '../../../tmp/evil'  →  /home/tmp/evil
```

Confirmed to resolve outside the intended directory. Exploitation requires an attacker-writable file at a reachable path, so it is not remotely exploitable in isolation — but combined with any file-write primitive, or a shared/multi-tenant filesystem, it becomes code execution. Its `/predict` handler accepts `Dict[str, Any]` with a source comment acknowledging that inputs are not validated against the trained feature schema, while `metadata.feature_names` is available two lines away.

> **Key Takeaway**
>
> The general defense is to treat any identifier that reaches the filesystem as untrusted input: resolve the candidate path and verify it is contained within the intended directory, or — simpler and better — validate the identifier against an allowlist of known models before touching the filesystem at all. `joblib.load` is `pickle.load`; the path that reaches it is a security boundary.

---

## 8. Scorecard

| Category | Kimi K3 | GLM 5.2 | Decided by |
|---|---:|---:|---|
| Repository Architecture | 7.5 | 7.0 | Judgment |
| Project Organization | 3.5 | **4.0** | Judgment |
| Configuration & Reproducibility | **7.0** | 4.0 | **Execution** |
| Data Pipeline | **7.0** | 3.5 | **Execution** |
| Training Pipeline | 6.0 | 5.0 | **Execution** |
| Hyperparameter Optimization | 3.5 | 2.5 | Source + execution |
| Evaluation | 7.0 | 6.5 | Judgment |
| Explainability | 3.5 | 3.5 | Judgment |
| Experiment Tracking | 3.5 | 2.0 | Source |
| Deployment | 6.0 | 4.5 | **Execution** |
| Testing | 3.5 | 3.0 | Judgment |
| Documentation | 3.5 | 3.5 | Judgment |
| Code Quality | 3.5 | 3.0 | Judgment |
| Production Readiness | 3.0 | 2.0 | Judgment |
| **Total** | **68 / 100** | **54 / 100** | |

GLM 5.2 wins Project Organization outright and ties Documentation and Explainability. Its margin of loss concentrates in the four categories marked **Execution** — Configuration & Reproducibility, Data Pipeline, Training Pipeline and Deployment — which together account for **9.0 of the 14-point gap (64%)**, despite being only 4 of 14 categories. Widening to every category not decided by pure judgment (adding Hyperparameter Optimization and Experiment Tracking) accounts for 11.5 points, or 82%.

Put differently: the categories a reviewer can score by reading alone produced a near-tie. The categories requiring execution produced the entire separation.

> **Benchmark Summary**
>
> A reviewer scoring these repositories from source and `pytest` output alone would plausibly rank GLM 5.2 higher, and we initially did. The ranking inverted under a single class of question: *is the number it printed true?*
>
> Every proxy signal for quality — architecture, test count, documentation volume, type coverage, CI configuration — pointed at the artifact with a dead leakage detector, an inverted comparator and an inert seed. **The proxies were not merely uninformative; they were anti-correlated with correctness on this sample.**

---

## 9. Engineering analysis: the trade the two models made

The results describe a coherent and opposite trade:

> **Kimi K3 optimized for the system being correct, and under-designed.
> GLM 5.2 optimized for the design being correct, and under-verified.**

Neither is a strictly superior strategy, and both artifacts are worse for lacking the other's discipline.

**GLM 5.2's design investment is real and would pay off.** Ask both to add a tenth model: GLM 5.2's factory and registry make it one registration; Kimi K3's unannotated wrapper dict with a base/subclass signature mismatch makes it a careful edit in several places. Ask both to support a new experiment variant: GLM 5.2's config inheritance makes it a five-line delta; Kimi K3 requires a full copied config. Over a multi-year horizon these compound in GLM 5.2's favor.

**Kimi K3's verification investment is also real, and compounds faster.** Its leakage test, determinism test and quality-floor assertions (`assert roc_auc > 0.7` rather than `assert result is not None`) mean a class of regression is caught at commit time rather than in a model review three weeks later. In ML systems that gap is the whole cost, because the intervening decisions all inherit the error.

The test-count comparison makes the point sharply:

| | Kimi K3 | GLM 5.2 |
|---|---:|---:|
| Tests | 45 | 83 |
| Tests asserting nothing | 0 | 3 |
| Leakage tests | 1 | 0 |
| Determinism tests | 1 | 0 |
| Multi-model comparator tests | ✅ | ❌ (single model) |
| Config validation tests | 1 field | 0 |

> **Key Takeaway — Test count is not test value**
>
> GLM 5.2 has 1.9× the tests and a better-organized suite that runs 2.5× faster. It also has three tests that assert nothing at all, a tuning test satisfied by an empty dict, and zero coverage of leakage or determinism.
>
> The diagnostic question for any test is: **if the behavior this test is named after broke, would this test fail?** Applied honestly, it reclassifies a surprising fraction of most suites as documentation.

**Both models share one failure mode**, and it is worth naming because it likely generalizes: each validated its work against exactly one problem shape — binary classification, integer labels, default metric, single model. Every deviation from that shape broke something. Multiclass broke Kimi K3. Multi-model regression broke GLM 5.2. Continuous targets broke GLM 5.2's CV fold logic *and* its cleaner. Neither model appears to have asked *"what input shape have I not tried?"* — a question that is cheap to ask and was, in both cases, the highest-yield question available.

---

## 10. Lessons for teams shipping AI-generated code

Six practices, each derived from a specific finding above.

**1. Execute before you review.** Our source-reading impression favored the artifact with four critical silent defects. Ten minutes of running front-ran several hours of reading.

**2. Interrogate outputs against domain reality, not against the tests.** `1.000` on Titanic. R² of 0.99 on noisy data. Beating published SOTA on a standard benchmark. These are the tells, and no self-authored suite surfaces them. If a model writes the implementation and the tests, a green suite establishes internal consistency and nothing more.

**3. Grep for over-scoped exception handlers.** `except Exception` followed by `pass`, `continue` or `logger.debug` is where programming errors go to hide. Ratio of silent handlers to total: Kimi K3 1/11, GLM 5.2 14/49 — and the ratio predicted where the silent failures were.

**4. Verify that config knobs move outputs.** Change one value, rerun, diff. GLM 5.2's `seed` was typed, documented and inert; two runs and a diff would have caught it. For reproducibility specifically, assert *both* directions — same seed identical, different seed different.

**5. Test the shapes your happy path never touches.** Multiclass. Continuous targets. Two models instead of one. String labels. Empty results. Both models were correct on their single validated shape and broken off it.

**6. Prefer structural guarantees to procedural ones.** Leakage prevented by `Pipeline` semantics survives refactoring; leakage prevented by statement ordering does not. Ask of any safety property: *is this enforced by a contract, or by everyone remembering?*

---

## 11. Which model would we choose?

Scoped to the evidence — one project, one generation each, one task class.

**For ML and data pipeline work: Kimi K3.** The categories it wins — reproducibility, leakage discipline, experiment tracking — are precisely those that determine whether downstream numbers mean anything. Its defects are mechanical and localized: two lines for multiclass, one line for the health endpoint, one `mv` for the `.dockerignore`, and an `imblearn` pipeline wrapper for SMOTE. Roughly a week to deployable.

**For architecture and scaffolding: GLM 5.2's design output is genuinely valuable.** If you are generating the skeleton of a system and supplying correctness review yourself, its factory-and-registry model layer, config inheritance and stage toggles are primitives worth having. We would port them directly.

**For anything where a silent wrong number is expensive** — model selection, evaluation harnesses, anything feeding a decision — weight verification behavior heavily and budget review accordingly. GLM 5.2's output requires three to four weeks and starts with a working leakage detector and an un-inverted comparator.

**A practical hybrid:** use the model with stronger design instincts for scaffolding, then a separate review pass — different model, or human — specifically targeting correctness properties the author would not think to test. The failure modes here were not subtle to *detect*; they were subtle to *think of*, which is exactly the kind of blind spot a second reviewer removes.

With BYOK this is a per-project decision rather than an inherited default, which is the practical reason any of this is actionable.

---

## 12. Limitations

Stated plainly, because the conclusions are only as strong as these allow.

**This is n=1 per model.** One generation each. LLM outputs are stochastic; a second run from either model could plausibly land several points either direction. **This case study characterizes two artifacts. It does not establish a ranking between two models,** and any reader treating it as one is over-reading the evidence. A defensible ranking needs k≥5 generations per model with variance reported.

**Prompt identity is unverified.** Both repositories contain model-authored plans with equivalently scoped goals and near-identical deliverable lists, which is good evidence the briefs matched. The literal prompt strings were not captured for byte-comparison. Prompt sensitivity is large in this regime and this is the most significant methodological gap.

**Generation parameters were not controlled.** Temperature, sampling settings, context configuration and agentic scaffolding were not held fixed or recorded.

**A majority of the rubric is judgment.** Roughly 55 of 100 points come from subjective assessment. We separated objective measurement (§4) from judgment (§5) and tagged the scorecard by decision basis, but a different qualified reviewer could shift individual categories by a point or two. The *findings* in §6 are reproducible facts; the *scores* are informed opinion.

**Single reviewer.** No inter-rater reliability check. The rubric was fixed before scoring, but not blind — repository identity was known during review, though model attribution was mapped only after scores were finalized.

**One task class.** A tabular ML framework rewards specific competencies. These results should not be extrapolated to frontend work, systems programming, distributed infrastructure or research code without re-running the benchmark in those domains.

**Timing is single-run, single-machine.** Runtimes in §4.1 are one measurement each on one VM, uncontrolled for cache state and background load. Treat as order-of-magnitude.

**Absence of evidence.** Findings report defects we located. Neither repository was exhaustively audited; both very likely contain issues neither pass surfaced.

---

## 13. Reproducibility

Both repositories are published as generated, with no post-hoc modifications. All commands are run from the consolidated review directory.

```bash
# Structure
AutoML_Comparison/
├── REPORT.md      # full 14-category technical review
├── BLOG.md        # this article
├── kimi-k3/       # package `automl`   — 68/100
└── glm-5.2/       # package `mlforge`  — 54/100
```

**Test suites**

```bash
cd kimi-k3  && ./venv/bin/python -m pytest tests/ -q    # 45 passed, ~224s
cd glm-5.2  && ./venv/bin/python -m pytest tests/ -q    # 83 passed, ~90s
```

**End-to-end training — the decisive comparison**

```bash
cd kimi-k3 && ./venv/bin/python -m automl.cli.main train --config configs/titanic.yaml
# → Dropping ID/leakage columns: ['alive']
# → roc_auc 0.9161

cd glm-5.2 && ./venv/bin/python -m mlforge train --config configs/examples/titanic.yaml
# → 1.0000 across all six metrics
```

**The dead leakage detector (§6.2)**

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
print('leakage issues:', [i.category for i in rep.issues if i.category == 'leakage_risk'])"
```

**The regression CV collapse (§6.6)**

```bash
cd glm-5.2 && ./venv/bin/python -c "
import numpy as np
y = np.random.randn(400)                      # continuous target
cv = min(5, max(2, min(np.unique(y, return_counts=True)[1])))
print('configured cv_folds = 5 -> actual cv used =', cv)"
```

**The health endpoint (§6.6)**

```bash
cd kimi-k3 && ./venv/bin/python -c "
from fastapi.testclient import TestClient
from automl.api.server import create_app
c = TestClient(create_app(model_path='/nonexistent.joblib'))
r = c.get('/health'); print('status:', r.status_code, '| body:', r.json())"
```

Remaining reproductions — inverted regression selection, seed inertness, multiclass failure, path resolution — are documented with full scripts in `REPORT.md`, along with file-and-line citations for every deduction in the scorecard.

---

## 14. Future work

The design of this benchmark suggests several extensions, roughly in order of value:

**Multiple generations per model (k≥5).** The single highest-value improvement. Converts anecdote into distribution and makes model-level claims defensible.

**Blind review.** Repository identity concealed during scoring; attribution revealed only afterward.

**Multiple independent reviewers** with inter-rater agreement reported per category, quantifying how much of the score is rubric and how much is reviewer.

**Automated leakage probes as a scored gate.** Several findings here are mechanically detectable: inject a known target-proxy column and assert it is dropped; run with two seeds and assert outputs differ; run a comparator with a deliberately dominated candidate and assert the better model wins. A harness of ~20 such probes would convert most of §6 from expert review into an objective metric — and would be independently useful as a CI stage for human-written ML code.

**Cross-domain replication** — the same protocol on a distributed systems task, a frontend application and a research codebase, to test whether the design-versus-verification split observed here is a property of these models or of this task class.

**Iterative-repair measurement.** Both artifacts were single-shot. Measuring how each model responds to *"your Titanic run reports 1.000 accuracy, investigate"* would test debugging capability, which is arguably more relevant to real workflows than first-draft quality.

---

## 15. Conclusion

**What surprised us.** That every conventional quality proxy pointed the wrong way. More code, more tests, better documentation, better type coverage, correctly configured CI — all favored the artifact with a dead safety check, an inverted comparator and an inert seed. We expected the proxies to be noisy. We did not expect them to be anti-correlated with correctness.

The second surprise was that GLM 5.2 *anticipated* the exact failure that undid it. The leakage detector exists. The design was right. It was defeated by a typo and an over-scoped `except`, which is a far more sobering failure mode than not having thought of it — because it means the gap was not knowledge but verification.

**What worked well.** Both models produced genuinely functional multi-module systems from a single brief — installable, runnable, containerized, serving over HTTP. Both independently chose sensible, current libraries. GLM 5.2's model-layer abstraction and config inheritance are patterns we would use in production. Kimi K3's leakage test, determinism test and MLflow version shim are the work of something that has internalized how these systems fail in practice.

**What failed.** Both models validated against a single problem shape and broke off it. Both wrote confidently incorrect docstrings — comments asserting guarantees the code does not provide, which is worse than silence because it stops the next reader from checking. Neither placed its repository under version control. Neither produced a deployable system, and the distance to deployable was three to four times larger for the higher-scoring-on-paper artifact.

**What we would change.** Run k≥5 generations per model and report variance — the single-sample design is this study's main weakness and we would not repeat it. Capture prompts verbatim for byte-comparison. Review blind. And build the automated probe harness described in §14, both to make the benchmark objective and because those probes belong in the CI of any ML codebase, regardless of who wrote it.

**The durable finding**, independent of which model produced which artifact:

> In ML systems, the failure that costs you is not the one that raises. It is the plausible number that flows quietly into every decision downstream. Test suites written by the author of the code — human or model — do not catch it, because catching it requires suspecting it.
>
> As more engineering work is generated rather than typed, the scarce skill shifts from writing the implementation to **knowing which invisible properties to interrogate.** Both of these artifacts are competent. Only one of them was checked.

---

### FAQ

**Which model is better at coding overall?**
This benchmark does not answer that. It measures one project, one generation each, one task class. On this sample Kimi K3 scored 68/100 and GLM 5.2 54/100, with the gap concentrated in execution-verifiable correctness rather than code generation ability — GLM 5.2 produced more code, more tests and better documentation.

**Is either artifact production-ready?**
No. Both are failing grades. Kimi K3's needs roughly a week of targeted fixes; GLM 5.2's needs three to four weeks starting with leakage detection and model selection.

**Why weight data leakage so heavily?**
Because it is silent and it invalidates everything downstream. A leaked model reports excellent metrics, passes review and fails in production with no error anywhere. Preventing it is the core value proposition of an ML automation framework, which is why the rubric weights it at 10 points.

**Is "clean before split" always leakage?**
No — §6.3 covers this. The test is whether the operation *estimates parameters from data*. Dropping a constant or ID column pre-split is a schema decision. Computing an imputation mean or IQR bound pre-split is a fitted parameter, and that is leakage.

**What is BYOK?**
Bring Your Own Key — supply your own provider API key and route work to any model you have access to, rather than being fixed to one provider's default. It is what makes per-project model selection an actual decision.

**Can I reproduce this?**
Yes. Every finding in §6 has a runnable command in §13 or in the full report, and both repositories are published as generated with no modifications.

---

*Benchmark conducted July 2026 using NEO's BYOK feature. Both frameworks were generated from equivalent specifications and reviewed against an identical rubric fixed before scoring. All findings were verified by execution against the code as committed. Model attribution was mapped after scores were finalized. Full technical review, both repositories and complete reproduction commands are published alongside this article.*
