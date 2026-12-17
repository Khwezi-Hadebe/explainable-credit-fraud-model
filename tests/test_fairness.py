import numpy as np
import pandas as pd
import pytest

from credit_risk.fairness import audit, audit_attribute


def test_rates_and_gaps_match_a_hand_example() -> None:
    # Group a: 4 customers, 2 flagged; group b: 4 customers, 1 flagged.
    y_true = np.array([1, 0, 0, 0, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    groups = pd.Series(list("aaaabbbb"), name="segment")
    result = audit_attribute(y_true, y_pred, groups, min_group_size=1)
    table = result.by_group.set_index("group")
    assert table.loc["a", "flag_rate"] == pytest.approx(0.5)
    assert table.loc["b", "flag_rate"] == pytest.approx(0.25)
    assert table.loc["a", "false_positive_rate"] == pytest.approx(1 / 3)
    assert result.flag_rate_difference == pytest.approx(0.25)
    assert result.flag_rate_ratio == pytest.approx(0.5)
    assert result.needs_review


def test_small_groups_are_reported_but_left_out_of_summaries() -> None:
    y_true = np.array([0] * 200 + [0] * 5)
    y_pred = np.array([0, 1] * 100 + [1] * 5)
    groups = pd.Series(["big"] * 200 + ["tiny"] * 5, name="segment")
    result = audit_attribute(y_true, y_pred, groups, min_group_size=100)
    assert set(result.by_group["group"]) == {"big", "tiny"}
    assert result.flag_rate_difference == 0.0
    assert not result.needs_review


def test_audit_covers_every_sensitive_column(clean_frame: pd.DataFrame) -> None:
    scores = np.random.default_rng(0).uniform(size=len(clean_frame))
    results = audit(clean_frame["default"], scores, 0.5, clean_frame[["sex", "age_band"]])
    assert [r.attribute for r in results] == ["sex", "age_band"]
    assert results[1].by_group["group"].iloc[0] == "under_30"
