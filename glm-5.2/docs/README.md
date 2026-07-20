# MLForge Documentation

Welcome to the MLForge documentation! MLForge is a production-ready ML automation framework that takes any structured/tabular dataset and automatically performs the full ML workflow.

## Table of Contents

- [Getting Started](getting-started.md) — Installation, first run, basic concepts
- [Configuration Reference](configuration.md) — Full YAML config reference
- [CLI Reference](cli-reference.md) — All CLI commands and options
- [Serving Guide](serving.md) — FastAPI inference server setup
- [Architecture](architecture.md) — Layered architecture and design patterns

## Overview

MLForge automates the complete ML lifecycle:

```
Data → Detect → Validate → EDA → Clean → Engineer Features → Split →
  Select Models → Tune (HPO) → CV → Compare → Evaluate →
  Explain (SHAP) → Persist → Track (MLflow) → Serve (FastAPI)
```

### Key Concepts

- **Config-Driven**: All behavior is controlled via YAML config files. No source code changes needed to switch datasets, models, or metrics.
- **Auto-Detection**: The framework automatically detects task type (classification vs regression), column types, and missing value patterns.
- **Leak-Proof**: All preprocessing is fit on the training set only using sklearn's Pipeline + ColumnTransformer.
- **Reproducible**: Global seeding ensures deterministic results across runs.
- **Modular**: Each processing stage is a separate, testable module. Stages can be enabled/disabled via config.
