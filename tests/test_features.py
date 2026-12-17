import numpy as np
import pandas as pd
import pytest

from credit_risk.data import SENSITIVE
from credit_risk.features import FEATURE_DESCRIPTIONS, FEATURES, engineer, feature_matrix


def test_matrix_has_fixed_columns_and_no_sensitive_attributes(clean_frame: pd.DataFrame) -> None:
    X = feature_matrix(clean_frame)
    assert list(X.columns) == FEATURES
    assert not {*SENSITIVE, "age"} & set(X.columns)
    assert np.isfinite(X.to_numpy()).all()


def test_every_feature_has_a_description() -> None:
    assert set(FEATURES) <= set(FEATURE_DESCRIPTIONS)


def test_engineered_values_on_a_hand_worked_row(clean_frame: pd.DataFrame) -> None:
    row = clean_frame.iloc[[0]].copy()
    row["credit_limit"] = 10_000
    row[[f"pay_status_{m}" for m in range(1, 7)]] = [2, 0, -1, 1, 0, -2]
    row[[f"bill_amount_{m}" for m in range(1, 7)]] = [5_000, 4_000, 0, -100, 1_000, 1_000]
    row[[f"pay_amount_{m}" for m in range(1, 7)]] = [2_000, 0, 500, 50, 9_000, 0]
    out = engineer(row).iloc[0]
    assert out["utilisation_recent"] == pytest.approx(0.5)
    assert out["max_months_late"] == 2
    assert out["months_with_late_payment"] == 2
    assert out["payment_ratio_recent"] == pytest.approx(0.5)  # 2,000 of the 4,000 August bill
    # Ratios: 0.5, 0/0 -> 1.0, 500/-100 -> 1.0, 50/1000 = 0.05, 9000/1000 capped at 1.5
    assert out["payment_ratio_avg"] == pytest.approx((0.5 + 1.0 + 1.0 + 0.05 + 1.5) / 5)
    assert out["bill_trend"] == pytest.approx(0.4)
