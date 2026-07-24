# Contributing

Thank you for improving MLForge.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Before opening a pull request

Run the same checks used in CI:

```bash
ruff check src tests
pytest
```

Keep changes focused, add tests for behavior changes, and update the
documentation when a public interface or configuration option changes.

## Reporting bugs

Open a GitHub issue with a minimal reproduction, the configuration used,
Python and operating-system versions, and the complete error message. Remove
credentials, private datasets, and other sensitive information first.
