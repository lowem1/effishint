UV  ?= uv
SRC := src tests examples

.DEFAULT_GOAL := help
.PHONY: help install secrets diagrams lock format format-check lint lint-fix typecheck test check build publish-test publish clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv, install the package with dev dependencies, and install git hooks
	$(UV) sync --all-extras
	$(UV) run pre-commit install

secrets:  ## Scan every file for secrets and strip notebook outputs (pre-commit hooks)
	$(UV) run pre-commit run --all-files

# Mermaid sources in docs/diagrams/*.mmd are rendered to SVG for viewers that can't render
# Mermaid themselves (GitHub's notebook preview, VS Code). Requires Docker.
MERMAID_IMAGE ?= minlag/mermaid-cli:11.4.2
diagrams:  ## Render docs/diagrams/*.mmd to SVG with mermaid-cli (Docker)
	@for f in docs/diagrams/*.mmd; do \
		echo "rendering $$f"; \
		docker run --rm -u $$(id -u):$$(id -g) -v "$$(pwd)/docs/diagrams:/data" $(MERMAID_IMAGE) \
			-i "/data/$$(basename $$f)" -o "/data/$$(basename $$f .mmd).svg" \
			-c /data/mermaid-config.json -b white || exit 1; \
	done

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
