"""The whole pipeline on synthetic data: train, save, reload, report."""

from pathlib import Path

import pandas as pd
import pytest

from credit_risk import artifacts
from credit_risk.config import Settings
from credit_risk.report import write_report
from credit_risk.train import run_training


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        random_seed=0,
        cost_false_negative=5.0,
        cost_false_positive=1.0,
    )


def test_pipeline_learns_signal_and_saves_a_complete_run(
    settings: Settings, clean_frame: pd.DataFrame
) -> None:
    result = run_training(settings, clean_frame)
    lgbm = result.metrics["models"]["lightgbm"]
    # The synthetic data has real signal, so both models must beat the no-skill baseline.
    assert lgbm["test"]["pr_auc"] > lgbm["test"]["prevalence"] + 0.1
    assert 0 < lgbm["thresholds"]["cost_optimal"] <= lgbm["thresholds"]["f1_optimal"] + 0.2

    run = artifacts.load_run(settings.artifacts_dir)
    assert len(run.scored_test) == len(run.shap_test) == result.metrics["rows"]["test"]
    assert {"score_lightgbm", "score_logistic", "sex", "age_band"} <= set(run.scored_test.columns)
    assert artifacts.load_lightgbm(settings.artifacts_dir).predict_proba is not None

    report = write_report(run, settings.reports_dir)
    text = report.read_text()
    assert "Ranking quality" in text and "Fairness at threshold" in text
    assert (settings.reports_dir / "figures" / "fairness_rates.png").exists()


def test_load_run_explains_what_to_do_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make train"):
        artifacts.load_run(tmp_path)
