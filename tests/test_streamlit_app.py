"""Run the dashboard headlessly with Streamlit's AppTest harness."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from credit_risk.config import Settings
from credit_risk.train import run_training

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def page_text(app: AppTest) -> str:
    return " ".join(str(m.value) for m in app.markdown)


def test_shows_an_empty_state_without_a_training_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CREDIT_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "No trained model found yet" in page_text(app)


def test_renders_every_tab_and_reacts_to_the_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_frame: pd.DataFrame
) -> None:
    monkeypatch.setenv("CREDIT_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    run_training(Settings.from_env(), clean_frame)

    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    tabs = [t.label for t in app.tabs]
    assert tabs == ["Overview", "Threshold", "Explain a customer", "Fairness"]
    text = page_text(app)
    assert "PR-AUC, LightGBM" in text
    assert "Main reasons for the risk" in [s.value for s in app.subheader]
    assert "Flag-rate ratio" in text

    app.slider[0].set_value(0.9).run()
    assert not app.exception
    assert "at threshold 0.90" in page_text(app)
