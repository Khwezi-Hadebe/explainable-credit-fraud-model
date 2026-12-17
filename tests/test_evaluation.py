import numpy as np
import pytest

from credit_risk.evaluation import (
    Costs,
    best_threshold,
    cost_sensitivity,
    decision_metrics,
    ranking_metrics,
    threshold_table,
)

Y = np.array([1, 1, 0, 0, 0, 0, 1, 0])
SCORES = np.array([0.9, 0.6, 0.55, 0.3, 0.2, 0.1, 0.25, 0.7])
COSTS = Costs(false_negative=5, false_positive=1)


def test_decision_metrics_match_a_hand_count() -> None:
    # Flagged at 0.5: 0.9 (TP), 0.6 (TP), 0.55 (FP), 0.7 (FP). Missed: 0.25 (FN).
    m = decision_metrics(Y, SCORES, 0.5, COSTS)
    counts = (m.true_positives, m.false_positives, m.false_negatives, m.true_negatives)
    assert counts == (2, 2, 1, 3)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(2 / 3)
    assert m.flag_rate == pytest.approx(0.5)
    assert m.cost_per_customer == pytest.approx((1 * 5 + 2 * 1) / 8)


def test_no_flags_gives_zero_precision_not_an_error() -> None:
    m = decision_metrics(Y, SCORES, 0.99, COSTS)
    assert m.precision == 0.0 and m.recall == 0.0 and m.f1 == 0.0


def test_costlier_misses_push_the_threshold_down() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2_000)
    scores = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(0, 1.5, 2_000))))
    cheap = best_threshold(threshold_table(y, scores, Costs(1, 1)))
    costly = best_threshold(threshold_table(y, scores, Costs(10, 1)))
    assert costly < cheap


def test_best_threshold_by_f1_picks_the_maximum() -> None:
    table = threshold_table(Y, SCORES, COSTS)
    chosen = best_threshold(table, "f1")
    assert table.loc[table["threshold"] == chosen, "f1"].iloc[0] == table["f1"].max()


def test_ranking_metrics_for_a_perfect_ranker() -> None:
    perfect = ranking_metrics(Y, Y.astype(float))
    assert perfect["pr_auc"] == pytest.approx(1.0)
    assert perfect["prevalence"] == pytest.approx(3 / 8)


def test_cost_sensitivity_has_one_row_per_ratio() -> None:
    table = cost_sensitivity(Y, SCORES, Y, SCORES, ratios=(1.0, 5.0))
    assert list(table["cost_ratio_fn_to_fp"]) == [1.0, 5.0]
    assert table["threshold"].is_monotonic_decreasing
