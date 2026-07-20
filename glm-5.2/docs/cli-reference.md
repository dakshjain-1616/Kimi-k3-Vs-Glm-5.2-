# CLI Reference

MLForge provides a Click-based CLI with 9 commands. All commands are accessible via the `mlforge` entry point.

## Global Options

| Option | Description |
|--------|-------------|
| `--help` | Show help message |

## Commands

### train

Train models with the full ML pipeline.

```bash
mlforge train --config <config_path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--config` | `-c` | path (required) | — | Path to YAML config file |
| `--data` | `-d` | path | config | Override dataset path |
| `--models` | `-m` | str | config | Comma-separated model names |
| `--trials` | `-n` | int | config | Override HPO n_trials |
| `--no-tune` | — | flag | false | Disable HPO tuning |
| `--no-explain` | — | flag | false | Disable explainability |
| `--no-track` | — | flag | false | Disable MLflow tracking |

**Example:**
```bash
mlforge train --config configs/examples/titanic.yaml --no-tune --no-explain
```

### evaluate

Evaluate a saved model on a dataset.

```bash
mlforge evaluate --model-id <id> --data <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--model-id` | `-m` | str (required) | — | Saved model ID |
| `--data` | `-d` | path (required) | — | Dataset to evaluate on |
| `--target` | `-t` | str | auto | Target column name |
| `--report-dir` | `-r` | path | reports/eval_cli | Directory for reports |
| `--model-dir` | — | str | models | Model directory |

**Example:**
```bash
mlforge evaluate -m random_forest_20240101_120000 -d datasets/titanic.csv --model-dir models/titanic
```

### predict

Make predictions with a saved model.

```bash
mlforge predict --model-id <id> --data <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--model-id` | `-m` | str (required) | — | Saved model ID |
| `--data` | `-d` | path (required) | — | Input data (CSV/Parquet/JSON) |
| `--output` | `-o` | path | stdout | Output file for predictions (JSON) |
| `--model-dir` | — | str | models | Model directory |

**Example:**
```bash
mlforge predict -m random_forest_20240101_120000 -d datasets/titanic.csv -o predictions.json --model-dir models/titanic
```

### compare

Compare all saved models in a directory.

```bash
mlforge compare --model-dir <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--model-dir` | `-m` | path | models | Model directory |
| `--output` | `-o` | path | none | Output comparison file (JSON) |

**Example:**
```bash
mlforge compare -m models/titanic -o comparison.json
```

### explain

Generate SHAP explanations and permutation importance for a model.

```bash
mlforge explain --model-id <id> --data <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--model-id` | `-m` | str (required) | — | Saved model ID |
| `--data` | `-d` | path (required) | — | Dataset for explanation |
| `--report-dir` | `-r` | path | reports/explain_cli | Output directory |
| `--model-dir` | — | str | models | Model directory |

**Example:**
```bash
mlforge explain -m random_forest_20240101_120000 -d datasets/titanic.csv --model-dir models/titanic
```

### benchmark

Benchmark multiple models with HPO.

```bash
mlforge benchmark --config <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--config` | `-c` | path (required) | — | Path to YAML config file |
| `--data` | `-d` | path | config | Override dataset path |
| `--models` | `-m` | str | config | Comma-separated model names |
| `--trials` | `-n` | int | 3 | HPO trials per model |

**Example:**
```bash
mlforge benchmark -c configs/examples/titanic.yaml -n 5
```

### serve

Start the FastAPI inference server.

```bash
mlforge serve [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--host` | `-h` | str | 0.0.0.0 | Host to bind |
| `--port` | `-p` | int | 8000 | Port to bind |
| `--model-id` | `-m` | str | latest | Model ID to serve |
| `--model-dir` | `-d` | str | models | Model directory |

**Example:**
```bash
mlforge serve -d models/titanic -p 8000
```

### clean

Remove generated artifacts.

```bash
mlforge clean [options]
```

| Option | Description |
|--------|-------------|
| `--reports` | Remove reports directory |
| `--models` | Remove models directory |
| `--mlruns` | Remove mlruns directory |
| `--all` | Remove all generated artifacts |

**Example:**
```bash
mlforge clean --all
```

### validate

Validate a dataset against a config.

```bash
mlforge validate --config <path> [options]
```

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--config` | `-c` | path (required) | — | Path to YAML config file |
| `--data` | `-d` | path | config | Override dataset path |

**Example:**
```bash
mlforge validate -c configs/examples/titanic.yaml
```
