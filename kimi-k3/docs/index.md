# AutoML Framework Documentation

Welcome to the AutoML framework docs — a production-ready automation layer for tabular machine learning.

## Contents

1. [Installation](installation.md) — environment setup and verification
2. [Quick Start](quickstart.md) — zero to deployed model in five minutes
3. [Architecture Overview](architecture.md) — pipeline design, module map, key engineering decisions
4. [Configuration Reference](configuration.md) — every YAML option, annotated
5. [HTTP API Reference](api.md) — `/predict`, `/health`, `/metadata`
6. [Deployment Guide](deployment.md) — Docker, Compose topology, operations
7. [Extensibility Guide](extensibility.md) — add models, transformers, metrics, stages

## TL;DR

```bash
pip install -e .
automl train --config configs/titanic.yaml
automl serve --model models/best_model.joblib --port 8000
```
