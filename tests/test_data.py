from pathlib import Path

import pandas as pd
import pytest

from credit_risk import data
from credit_risk.data import TARGET, DataValidationError, clean, split, validate
from credit_risk.profile import default_rate_by, profile_markdown


def test_clean_renames_and_decodes(raw_frame: pd.DataFrame) -> None:
    df = clean(raw_frame)
    assert "pay_status_1" in df.columns and "PAY_0" not in df.columns
    assert set(df["sex"]) == {"male", "female"}
    assert set(df["education"]) <= {"graduate_school", "university", "high_school", "other"}
    assert set(df["marital_status"]) <= {"married", "single", "other"}
    assert set(df["age_band"]) <= {"under_30", "30_39", "40_49", "50_plus"}
    validate(df)


def test_clean_rejects_missing_columns(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="LIMIT_BAL"):
        clean(raw_frame.drop(columns=["LIMIT_BAL"]))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (TARGET, 2, "target"),
        ("credit_limit", 0, "credit limits"),
        ("age", 12, "ages"),
        ("pay_status_3", 11, "repayment status"),
        ("customer_id", 1, "duplicate"),
    ],
)
def test_validate_catches_bad_values(
    clean_frame: pd.DataFrame, column: str, value: int, message: str
) -> None:
    broken = clean_frame.copy()
    broken.loc[1, column] = value
    with pytest.raises(DataValidationError, match=message):
        validate(broken)


def test_split_is_stratified_and_disjoint(clean_frame: pd.DataFrame) -> None:
    splits = split(clean_frame, seed=1)
    sizes = [len(splits.train), len(splits.valid), len(splits.test)]
    assert sum(sizes) == len(clean_frame)
    assert sizes[0] == pytest.approx(0.6 * len(clean_frame), abs=2)
    ids = [set(s["customer_id"]) for s in (splits.train, splits.valid, splits.test)]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2])
    overall = clean_frame[TARGET].mean()
    assert splits.test[TARGET].mean() == pytest.approx(overall, abs=0.02)


def test_prepare_round_trips_through_parquet(
    tmp_path: Path, raw_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data, "load_raw", lambda _: raw_frame)
    out = tmp_path / "clean.parquet"
    data.prepare(tmp_path / "raw.xls", out)
    assert data.load_clean(out).shape == clean(raw_frame).shape


def test_load_clean_explains_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        data.load_clean(tmp_path / "nope.parquet")


def test_profile_reports_group_rates(clean_frame: pd.DataFrame) -> None:
    rates = default_rate_by(clean_frame, "sex")
    assert rates["customers"].sum() == len(clean_frame)
    report = profile_markdown(clean_frame)
    assert "Default rate by age_band" in report
