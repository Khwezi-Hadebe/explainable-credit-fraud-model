from pathlib import Path

import pytest

from credit_risk.cli import main
from credit_risk.config import PROJECT_ROOT, Settings


def test_defaults_point_inside_the_project(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CREDIT_DATA_DIR", "CREDIT_ARTIFACTS_DIR", "CREDIT_COST_FN", "CREDIT_COST_FP"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.raw_dir == PROJECT_ROOT / "data" / "raw"
    assert settings.cost_false_negative == 5.0
    assert settings.cost_false_positive == 1.0


def test_environment_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDIT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CREDIT_COST_FN", "8")
    settings = Settings.from_env()
    assert settings.data_dir == tmp_path.resolve()
    assert settings.cost_false_negative == 8.0


@pytest.mark.parametrize("value", ["abc", "-1", "0"])
def test_bad_costs_are_rejected(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDIT_COST_FP", value)
    with pytest.raises(ValueError, match="CREDIT_COST"):
        Settings.from_env()


def test_info_command_prints_settings(capsys: pytest.CaptureFixture[str]) -> None:
    main(["info"])
    assert "Error costs" in capsys.readouterr().out
