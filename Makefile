# Explainable credit default model: common commands. Run `make help` for the list.

# Load .env (if present) and pass every variable on to Python.
-include .env
export

PY_SRC := src tests app
# Streamlit widget colours, generated from the design tokens (see app/theme.py).
THEME_FLAGS = $(shell uv run python -m app.theme)

# LightGBM's macOS wheel links against libomp but does not ship it. If Homebrew's libomp is
# not installed, point the dynamic loader at the identical copy bundled inside scikit-learn.
# The variable is set inline on each command because macOS strips DYLD_* variables from the
# environment of /bin/sh, so `export` would not reach Python.
RUN := uv run
ifeq ($(shell uname -s),Darwin)
  ifeq ($(wildcard /usr/local/opt/libomp/lib/libomp.dylib /opt/homebrew/opt/libomp/lib/libomp.dylib),)
    RUN := DYLD_FALLBACK_LIBRARY_PATH="$(CURDIR)/.venv/lib/python3.12/site-packages/sklearn/.dylibs" uv run
  endif
endif

.PHONY: help setup info download data profile train report explain app test lint format clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*## ' $(firstword $(MAKEFILE_LIST)) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Install Python 3.12 dependencies and create .env
	uv sync --python 3.12
	@test -f .env || cp .env.example .env

info:  ## Show configured folders, seed and error costs
	$(RUN) python -m credit_risk info

download:  ## Download the UCI credit default dataset into data/raw
	$(RUN) python -m credit_risk download

data: download  ## Download, clean and validate the data (writes data/processed)
	$(RUN) python -m credit_risk prepare

profile:  ## Write class balance and default rate per group to reports/data_profile.md
	$(RUN) python -m credit_risk profile

train:  ## Train, tune the threshold, explain with SHAP, audit fairness, write reports/results.md
	$(RUN) python -m credit_risk train

report:  ## Rebuild reports/results.md and figures from the last training run
	$(RUN) python -m credit_risk report

explain:  ## Print reason codes for the five highest-risk test customers
	$(RUN) python -m credit_risk explain

app:  ## Start the dashboard on http://localhost:8501
	$(RUN) python -m streamlit run app/streamlit_app.py $(THEME_FLAGS)

test:  ## Run the tests (no download needed)
	$(RUN) python -m pytest

lint:  ## Lint, format-check and type-check the code
	$(RUN) ruff check $(PY_SRC)
	$(RUN) ruff format --check $(PY_SRC)
	$(RUN) mypy

format:  ## Auto-format the code
	$(RUN) ruff check --fix $(PY_SRC)
	$(RUN) ruff format $(PY_SRC)

clean:  ## Remove caches (keeps downloaded data and trained models)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
