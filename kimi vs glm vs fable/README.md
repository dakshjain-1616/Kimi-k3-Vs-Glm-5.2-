# Kimi K3 vs GLM 5.2 vs Fable 5

Three generated tabular-ML frameworks evaluated with one reproducible protocol.

| Artifact | Package | Source LOC | Test LOC | Native tests |
|---|---|---:|---:|---:|
| Kimi K3 | `automl` | 2,562 | 588 | 45 passed |
| GLM 5.2 | `mlforge` | 5,761 | 1,140 | 83 passed |
| Fable 5 | `mlforge` | 3,037 | 479 | 37 passed |

The detailed evidence is in [REPORT.md](REPORT.md), the narrative is in
[BLOG.md](BLOG.md), and captured commands/results are under `evidence/`.

## Reproduce

```bash
cd "kimi vs glm vs fable"
python3 verify_comparison.py
python3 make_gif.py
python3 make_gif_short.py
```

The harness records native test results, source measurements, dataset hashes,
and adversarial probes. It does not modify the three source repositories.

## Scope

This is n=1 per generated artifact, not a general ranking of the underlying
models. Scores are rescored from zero using the existing 14-category,
100-point production rubric. The existing two-way comparison remains
unchanged in `../kimi k3 vs glm 5.2/`.
