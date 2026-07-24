# Comparative Engineering Review: Kimi K3 vs GLM 5.2 vs Fable 5

**Evidence-verified review of three generated tabular ML frameworks**  
Date: 2026-07-24 · Scope: one generated artifact per model

## Executive summary

All three repositories contain substantial, runnable AutoML systems and all
three native test suites passed:

| Repository | Native tests | Source LOC | Test LOC | Key verified result |
|---|---:|---:|---:|---|
| Kimi K3 | 45/45 | 2,562 | 588 | `/health` returns 200 when no model is loaded |
| GLM 5.2 | 83/83 | 5,761 | 1,140 | Leakage detector calls `ngroups()` and swallows the error |
| Fable 5 | 37/37 | 3,037 | 479 | Proxy column is accepted; validator has no leakage check |

The test suites are evidence that the code runs. They are not evidence that
the generated ML numbers are trustworthy. The decisive probes found silent
failure modes in all three, with the most consequential being leakage
handling, readiness semantics, and unsafe model loading.

## Method

The comparison uses four passes: structural inventory, source tracing,
execution of native tests, and adversarial probes. Results are captured by
`verify_comparison.py`; logs and measurements are under `evidence/`.

The Kimi and GLM Titanic files have SHA-256
`81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2`.
Fable's committed copy has a different hash, so raw headline metrics are not
treated as a controlled comparison. The report therefore separates native
results from the shared-protocol findings.

## Verified findings

### Kimi K3

- The complete native suite passed in 244.10 seconds.
- The health probe returned HTTP 200 with `{'status': 'model_not_loaded'}` for
  a nonexistent model path. A container or readiness probe can therefore be
  considered healthy while every prediction request fails.
- The prior Titanic run reports ROC-AUC 0.9161 after dropping `alive`, but the
  framework still has a broken multiclass ROC-AUC path and SMOTE-before-CV
  leakage risk documented in the original review.

### GLM 5.2

- The complete native suite passed: 83 tests in 44.20 seconds.
- Titanic contains a perfect `alive → survived` target proxy. The validator
  source calls the `ngroups` property as `ngroups()` inside a blanket
  `except Exception`, so the leakage warning is silently lost.
- The captured probe confirmed the proxy relationship before the validator
  probe failed at the report adapter boundary; source inspection and the
  existing committed run report establish the silent-detector defect.
- The prior committed Titanic report consequently records perfect metrics on
  a leaked feature. The earlier review also reproduced inverted regression
  selection, an inert seed, test-set cleaning leakage, and unsafe model-path
  handling.

### Fable 5

- The complete native suite passed: 37 tests.
- A synthetic `known_proxy = survived` column was added to Titanic. Fable's
  validator returned `Validation: PASSED` and emitted no leakage issue.
- Fable's validator implements structural checks only; the source contains no
  `_check_leakage` implementation. Its serving bundle loader calls
  `joblib.load` on a caller-selected path, so artifact loading must be treated
  as trusted-input-only.
- Fable's pipeline does place preprocessing inside the cross-validation
  pipeline and threads seeds through model construction, which are positive
  design choices; they do not compensate for the missing leakage guard.

## Rescored rubric

Scores use the existing production-weighted categories: Architecture (10),
Organization (5), Configuration/Reproducibility (10), Data (10), Training
(10), HPO (5), Evaluation (10), Explainability (5), Tracking (5), Deployment
(10), Testing (5), Documentation (5), Code Quality (5), and Production
Readiness (5). Objective findings and judgment are reported separately.

| Category | Max | Kimi K3 | GLM 5.2 | Fable 5 |
|---|---:|---:|---:|---:|
| Architecture | 10 | 7.5 | 7.0 | 7.5 |
| Organization | 5 | 3.5 | 4.0 | 3.5 |
| Configuration & reproducibility | 10 | 7.0 | 4.0 | 7.0 |
| Data pipeline | 10 | 7.0 | 3.5 | 4.5 |
| Training pipeline | 10 | 6.0 | 5.0 | 6.0 |
| HPO | 5 | 3.5 | 2.5 | 3.5 |
| Evaluation | 10 | 7.0 | 6.5 | 6.5 |
| Explainability | 5 | 3.5 | 3.5 | 3.5 |
| Tracking | 5 | 3.5 | 2.0 | 3.5 |
| Deployment | 10 | 6.0 | 4.5 | 4.5 |
| Testing | 5 | 3.5 | 3.0 | 2.5 |
| Documentation | 5 | 3.5 | 3.5 | 3.5 |
| Code quality | 5 | 3.5 | 3.0 | 3.0 |
| Production readiness | 5 | 3.0 | 2.0 | 2.0 |
| **Total** | **100** | **68** | **54** | **61** |

These are artifact scores, not model scores. Fable lands between the earlier
two because its pipeline and reproducibility design are credible, while its
validator and trusted-path loading leave production-critical gaps.

## Reproduction commands

```bash
cd "/home/azureuser/AutoML_Comparison/kimi vs glm vs fable"
python3 verify_comparison.py
```

The native commands captured by the harness are `./venv/bin/python -m pytest
tests -q` in each repository. The probe logs are:

- `evidence/logs/kimi_health_probe.log`
- `evidence/logs/glm_leakage_probe.log`
- `evidence/logs/fable_proxy_validation_probe.log`

The GLM probe's nonzero status is itself recorded: the framework validator
returned an object without the adapter's assumed `to_dict()` method. It is not
silently converted into a pass.

## Limitations

- n=1 generated artifact per model; this is not a population-level model
  ranking.
- The three committed Titanic files are not byte-identical, so native scores
  must not be compared as if they were a controlled benchmark.
- Docker daemon execution was not available; Docker results are static only.
- Some prior findings are incorporated from the original two-way report and
  remain explicitly labeled as prior evidence.
- A passing self-authored test suite measures internal consistency, not
  adversarial correctness.
