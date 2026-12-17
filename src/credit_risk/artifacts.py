"""Where a training run's outputs live on disk, and how to read them back.

The training pipeline writes these files; the dashboard and the report only read them. Keeping
both sides here means the file layout is defined in one place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import pandas as pd

LIGHTGBM_FILE = "lightgbm.joblib"
LOGISTIC_FILE = "logistic.joblib"
SCORED_TEST_FILE = "scored_test.parquet"
SHAP_TEST_FILE = "shap_test.parquet"
THRESHOLDS_FILE = "thresholds_valid.parquet"
METRICS_FILE = "metrics.json"


@dataclass(frozen=True)
class RunArtifacts:
    """Everything the dashboard needs from one training run."""

    scored_test: pd.DataFrame  # ids, target, scores, sensitive groups and model features
    shap_test: pd.DataFrame  # SHAP values aligned row by row with scored_test
    thresholds_valid: pd.DataFrame  # decision metrics per threshold on the validation set
    metrics: dict[str, Any]


def save_run(
    folder: Path,
    *,
    lightgbm_model: lgb.LGBMClassifier,
    logistic_model: object,
    scored_test: pd.DataFrame,
    shap_test: pd.DataFrame,
    thresholds_valid: pd.DataFrame,
    metrics: dict[str, Any],
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(lightgbm_model, folder / LIGHTGBM_FILE)
    joblib.dump(logistic_model, folder / LOGISTIC_FILE)
    scored_test.to_parquet(folder / SCORED_TEST_FILE, index=False)
    shap_test.to_parquet(folder / SHAP_TEST_FILE, index=False)
    thresholds_valid.to_parquet(folder / THRESHOLDS_FILE, index=False)
    (folder / METRICS_FILE).write_text(json.dumps(metrics, indent=2))


def run_exists(folder: Path) -> bool:
    files = (SCORED_TEST_FILE, SHAP_TEST_FILE, THRESHOLDS_FILE, METRICS_FILE)
    return all((folder / name).exists() for name in files)


def load_run(folder: Path) -> RunArtifacts:
    if not run_exists(folder):
        raise FileNotFoundError(f"No training run in {folder}. Run `make train` first.")
    return RunArtifacts(
        scored_test=pd.read_parquet(folder / SCORED_TEST_FILE),
        shap_test=pd.read_parquet(folder / SHAP_TEST_FILE),
        thresholds_valid=pd.read_parquet(folder / THRESHOLDS_FILE),
        metrics=json.loads((folder / METRICS_FILE).read_text()),
    )


def load_lightgbm(folder: Path) -> lgb.LGBMClassifier:
    model: lgb.LGBMClassifier = joblib.load(folder / LIGHTGBM_FILE)
    return model
