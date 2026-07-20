# Contributing

Thanks for helping improve the AutoML framework!

## Development setup

```bash
git clone <repo-url> AutoML && cd AutoML
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q          # must pass before you start
```

## Ground rules

1. **Config over code** — new behavior must be exposed via `AutoMLConfig`, never hardcoded.
2. **Determinism** — thread `seed` through every RNG consumer; never call unseeded RNGs.
3. **No train/serve skew** — anything learned from data lives inside the fitted bundle.
4. **Tests required** — new modules need unit tests; pipeline changes need integration coverage. Keep the suite under ~5 minutes (use small synthetic fixtures, tiny `n_trials`).
5. **Fail fast** — validate assumptions and raise the framework's typed exceptions (`ConfigError`, `DetectionError`, `InferenceError`, …) with actionable messages.

## Workflow

1. Open an issue describing the change (or pick an existing one).
2. Branch from `main`: `git checkout -b feat/my-change`.
3. Implement + tests + docs.
4. `pytest tests/ -q` green; run a smoke pipeline:
   `automl train --config configs/titanic.yaml`.
5. Open a PR; CI (GitHub Actions) must pass.

## Code style

- Python ≥ 3.11, type hints on public APIs, Google-style docstrings.
- Keep modules focused; prefer composition in `PipelineContext` over global state.
- No blanket `except Exception` in library code (the explainability stage's documented graceful-degradation path is the sanctioned exception).

## Adding models / transformers / stages

See [docs/extensibility.md](docs/extensibility.md) — most extensions should not require pipeline edits. If yours does, that's a design smell: discuss in the issue first.
