UV  ?= uv
SRC := src tests examples

.DEFAULT_GOAL := help
.PHONY: help install secrets lock format format-check lint lint-fix typecheck test check build publish-test publish clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv, install the package with dev dependencies, and install git hooks
	$(UV) sync --all-extras
	$(UV) run pre-commit install

secrets:  ## Scan every file for secrets and strip notebook outputs (pre-commit hooks)
	$(UV) run pre-commit run --all-files

lock:  ## Update uv.lock after changing dependencies
	$(UV) lock

format:  ## Format code with black and sort imports with ruff
	$(UV) run ruff check --select I --fix $(SRC)
	$(UV) run black $(SRC)

format-check:  ## Check formatting without changing files
	$(UV) run black --check --diff $(SRC)

lint:  ## Lint with ruff
	$(UV) run ruff check $(SRC)

lint-fix:  ## Lint with ruff and apply safe fixes
	$(UV) run ruff check --fix $(SRC)

typecheck:  ## Type-check with mypy
	$(UV) run mypy

test:  ## Run the test suite
	$(UV) run pytest

check: format-check lint typecheck test  ## Run everything CI should run

build: clean check  ## Run checks, then build sdist and wheel into dist/
	$(UV) build
	$(UV)x twine check dist/*

publish-test: build  ## Upload to TestPyPI
	$(UV) publish --publish-url https://test.pypi.org/legacy/

publish: build  ## Upload to PyPI
	$(UV) publish

clean:  ## Remove build artefacts and caches
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
