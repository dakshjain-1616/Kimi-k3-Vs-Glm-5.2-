.PHONY: help install install-dev uninstall test test-cov lint format typecheck clean serve build

PYTHON ?= python
VENV ?= venv

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install package in editable mode
	$(PYTHON) -m pip install -e .

install-dev:  ## Install with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

uninstall:  ## Uninstall package
	$(PYTHON) -m pip uninstall -y mlforge

test:  ## Run tests
	$(PYTHON) -m pytest tests/ -v

test-cov:  ## Run tests with coverage
	$(PYTHON) -m pytest tests/ --cov=mlforge --cov-report=term-missing

lint:  ## Lint with flake8
	$(PYTHON) -m flake8 src/mlforge tests

format:  ## Format code with black + isort
	$(PYTHON) -m black src/mlforge tests
	$(PYTHON) -m isort src/mlforge tests

typecheck:  ## Type-check with mypy
	$(PYTHON) -m mypy src/mlforge

clean:  ## Remove build artifacts and caches
	rm -rf build/ dist/ *.egg-info src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +

serve:  ## Start FastAPI server
	$(PYTHON) -m uvicorn mlforge.serving.app:app --host 0.0.0.0 --port 8000 --reload

build:  ## Build sdist + wheel
	$(PYTHON) -m build
