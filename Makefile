# Explainable credit default model: common commands. Run `make help` for the list.

# Load .env (if present) and pass every variable on to Python.
-include .env
export

PY_SRC := src tests

# LightGBM's macOS wheel links against libomp but does not ship it. If Homebrew's libomp is
# not installed, point the dynamic loader at the identical copy bundled inside scikit-learn.
ifeq ($(shell uname -s),Darwin)
  ifeq ($(wildcard /usr/local/opt/libomp/lib/libomp.dylib /opt/homebrew/opt/libomp/lib/libomp.dylib),)
    export DYLD_FALLBACK_LIBRARY_PATH := $(CURDIR)/.venv/lib/python3.12/site-packages/sklearn/.dylibs
  endif
endif

.PHONY: help setup info test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show configured folders, seed and error costs
	uv run credit-risk info

test:  ## Run the tests (no download needed)
	uv run pytest

lint:  ## Lint, format-check and type-check the code
	uv run ruff check $(PY_SRC)
	uv run ruff format --check $(PY_SRC)
	uv run mypy

format:  ## Auto-format the code
	uv run ruff check --fix $(PY_SRC)
	uv run ruff format $(PY_SRC)

clean:  ## Remove caches (keeps downloaded data and trained models)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
