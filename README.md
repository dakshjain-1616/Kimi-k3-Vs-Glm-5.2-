# Kimi K3 vs GLM 5.2 — Production ML Engineering Benchmark

**Two frontier models were given equivalent briefs: build a production-ready ML automation framework. This repository contains both artifacts as generated, a full technical review, and reproduction commands for every finding.**

[![Findings: execution-verified](https://img.shields.io/badge/findings-execution--verified-brightgreen)]()
[![Scope: n=1 per model](https://img.shields.io/badge/scope-n%3D1%20per%20model-orange)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)]()

---

## TL;DR

| | Kimi K3 | GLM 5.2 |
|---|---:|---:|
| Package | `automl` | `mlforge` |
| Source LOC | 2,562 | 5,761 |
| Tests | 45 / 45 passed | 83 / 83 passed |
| End-to-end run | ✅ 88 s | ✅ 118 s |
| **Reported Titanic ROC-AUC** | **0.9161** | **1.0000** ⚠️ |
| **Benchmark score** | **68 / 100** | **54 / 100** |

Both models shipped working software. Both test suites are green. Static review favored the larger artifact — **execution inverted the ranking.**

GLM 5.2's flagship example reports a perfect score on all six classification metrics because a target-proxy column reaches the model. Its leakage detector contains a one-character bug (`ngroups` invoked as `ngroups()`) that a broad `except Exception` has silenced since the file was written.

Neither artifact is production-ready.

---

## What's here

```
.
├── README.md      ← you are here
├── BLOG.md        ← published case study (~18 min read)
├── REPORT.md      ← full 14-category technical review, file:line citations
├── kimi-k3/       ← Repository A · package `automl`  · 68/100
└── glm-5.2/       ← Repository B · package `mlforge` · 54/100
```

Both frameworks are committed **exactly as generated**. No bug fixes, no cleanup, no post-hoc edits. The defects described in the review are present in the code.

| Document | Audience | Contents |
|---|---|---|
| **[BLOG.md](BLOG.md)** | Engineers, general | Narrative case study — why existing benchmarks miss this, methodology, findings, engineering lessons, limitations |
| **[REPORT.md](REPORT.md)** | Reviewers, auditors | Independent per-repo reviews, all 14 categories with justification, every deduction cited to file and line |

### Evidence

Both frameworks gitignore their own `datasets/` and `reports/` directories — sensible for a normal project, but here those files *are* the evidence. They are committed deliberately (`git add -f`), so the findings can be inspected without re-running anything:

| Path | What it shows |
|---|---|
| `glm-5.2/reports/titanic/pipeline_report.json` | **The smoking gun.** `alive` listed in `boolean_cols` with a `onehot` encoder, `best_score: 1.0`, and `validation: PASSED (0 errors)` |
| `kimi-k3/reports/leaderboard.csv` · `evaluation_report.json` | Kimi K3's per-model validation scores and the 0.9161 test result |
| `kimi-k3/reports/validation_report.json` | Its leakage detection firing on `alive` |
| `*/datasets/titanic.csv` | The shared input — required by every reproduction command |
| `*/plans/plan.md` | Each model's own implementation plan, evidencing equivalent brief scope |

Excluded: virtualenvs (~2 GB each), `mlruns/`, and `*.joblib` model binaries — all regenerable.

---

## Why this benchmark exists

Code-generation benchmarks measure function-level correctness against tests that already exist. That assumption breaks for ML engineering, where the characteristic failure is not an exception but **a plausible number that is quietly wrong.**

Data leakage doesn't raise. A model selected on an inverted metric doesn't crash. A seed that silently does nothing produces output that looks reproducible until someone tries to reproduce it.

If a model writes both the implementation and the tests — as in any realistic agentic workflow — a green suite establishes internal consistency and nothing more. This benchmark tests the gap between the two.

---

## Headline findings

Every finding below was reproduced by execution, not inferred from reading.

### GLM 5.2

| Finding | Impact |
|---|---|
| Leakage detector never executes — `ngroups` property called as a method, `TypeError` absorbed by broad `except` | Flagship demo ships a target-leaked model reporting 1.000 |
| Regression comparator maximizes RMSE | Selects and persists the **worst** model on every regression task |
| `seed` config field is inert | Output bit-identical at `seed: 42` and `seed: 999` |
| Cleaner fits imputation/IQR statistics before the split | Test-set leakage; for regression, clips the target itself |
| Unsanitized `model_id` → `joblib.load` | CWE-22 + CWE-502 path; container also runs as root |
| Regression HPO silently uses 2-fold CV | `cv_folds: 5` ignored for all regression tasks |

### Kimi K3

| Finding | Impact |
|---|---|
| Multiclass classification entirely broken | Any 3+ class dataset fails with a misattributed error |
| `/health` returns 200 with no model loaded | Container passes readiness probes, then 503s every request |
| `.dockerignore` in `docker/` not context root | 2.0 GB `venv/` ships as build context every build |
| SMOTE applied before tuning CV | Synthetic points cross fold boundaries, inflating scores |

**Both:** validated against a single problem shape and broke off it; shipped confidently incorrect docstrings; no version control.

---

## Reproducing

Both repositories ship with their original virtualenvs excluded (see `.gitignore`). Recreate:

```bash
# Kimi K3
cd kimi-k3
python3.12 -m venv venv && ./venv/bin/pip install -e . -q
./venv/bin/python -m pytest tests/ -q                        # 45 passed
./venv/bin/python -m automl.cli.main train --config configs/titanic.yaml
# → Dropping ID/leakage columns: ['alive']   → roc_auc 0.9161

# GLM 5.2
cd ../glm-5.2
python3.12 -m venv venv && ./venv/bin/pip install -e . -q
./venv/bin/python -m pytest tests/ -q                        # 83 passed
./venv/bin/python -m mlforge train --config configs/examples/titanic.yaml
# → 1.0000 across all six metrics
```

**The single most illustrative check** — GLM 5.2's leakage detector on a dataset containing a perfect target proxy:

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
print('leakage issues found:', [i.category for i in rep.issues if i.category == 'leakage_risk'])"
```

```
ngroups is a int
ngroups() raises: TypeError 'int' object is not callable
leakage issues found: []
```

Full command set for every finding: [BLOG.md §13](BLOG.md) and the appendix of [REPORT.md](REPORT.md).

---

## Methodology in brief

Four passes, ordered so impressions formed before execution could be measured against it:

```
1. Structural    file trees, LOC, manifests, packaging
2. Source        module-by-module; trace orchestration; stage ordering
3. Execution     both test suites; both CLIs end-to-end on shared data
4. Adversarial   purpose-built scripts to falsify each critical claim
```

Scoring is 100 points across 14 categories, weighted by production impact. **Objective measurement and subjective judgment are reported separately** — the scorecard tags each category by decision basis.

Explicitly excluded from scoring: prose quality, README confidence, commit hygiene, and volume of any kind. LOC and test count are reported as observations, never as merit.

---

## Limitations

Read these before citing the result.

- **n=1 per model.** One generation each. LLM output is stochastic. **This characterizes two artifacts, not two models.** A defensible model-level ranking needs k≥5 with variance reported.
- **Prompt identity unverified.** Both repos contain model-authored plans with equivalently scoped goals, but literal prompt strings were not captured for byte-comparison.
- **Generation parameters uncontrolled.** Temperature, sampling and scaffolding were not held fixed or recorded.
- **~55 of 100 points are judgment.** Findings are reproducible facts; scores are informed opinion.
- **Single, non-blind reviewer.** Rubric fixed before scoring; model attribution mapped after scores were final.
- **One task class.** Do not extrapolate to frontend, systems, or research code without re-running.
- **Absence of evidence.** Neither repo was exhaustively audited; both likely contain issues neither pass surfaced.

---

## Environment

| | |
|---|---|
| Platform | Linux 6.17 (Azure VM) |
| Python | 3.12 |
| Orchestration | NEO, BYOK routing |
| Shared dataset | seaborn Titanic (891 × 15) |
| Supplementary | Synthetic linear regression (n=400), synthetic 3-class (n=450) |
| Date | July 2026 |

---

## Future work

- **k≥5 generations per model** — highest-value improvement; converts anecdote to distribution
- **Blind review** with identity concealed during scoring
- **Multiple reviewers** with inter-rater agreement per category
- **Automated leakage/determinism probe harness** — inject a known target proxy and assert it's dropped; run two seeds and assert outputs differ; run a comparator with a dominated candidate and assert the better model wins. Would convert most findings from expert review into an objective metric, and belongs in CI for human-written ML code too.
- **Cross-domain replication** and **iterative-repair measurement** (how each model responds to *"your run reports 1.000 accuracy, investigate"*)

---

## Contributing

Corrections are welcome and will be applied. If you can show a finding is wrong, open an issue with the command and output that demonstrates it — that is the same standard every claim here was held to.

Useful contributions:
- Additional generations from either model, to address the n=1 limitation
- Independent scoring against the rubric in `REPORT.md`
- Replication on a different task class

---

## License

MIT — see [LICENSE](LICENSE).

The two framework repositories are published as generated for research and educational purposes. `kimi-k3/` carries its own MIT license as produced by the model; `glm-5.2/` was generated without a license file, which is itself noted as a finding in the review.

---

*Benchmark conducted July 2026 using NEO's BYOK feature. All findings verified by execution against the code as committed.*
