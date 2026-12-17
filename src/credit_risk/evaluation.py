"""Metrics for imbalanced classification and cost-based threshold selection.

A positive prediction means "high risk of default", which in practice means decline or refer
the application. Costs are relative: only their ratio affects which threshold is chosen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ArrayLike = np.ndarray | pd.Series

THRESHOLD_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)


@dataclass(frozen=True)
class Costs:
    false_negative: float  # approved a customer who then defaulted
    false_positive: float  # declined a customer who would have repaid


@dataclass(frozen=True)
class DecisionMetrics:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    flag_rate: float
    cost_per_customer: float

    def as_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def ranking_metrics(y_true: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC is the headline; its no-skill level is the prevalence."""
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "prevalence": float(np.mean(y_true)),
    }


def decision_metrics(
    y_true: ArrayLike, scores: ArrayLike, threshold: float, costs: Costs
) -> DecisionMetrics:
    """Confusion counts, precision, recall and average cost when flagging scores >= threshold."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(scores) >= threshold
    tp = int(np.sum(flagged & y))
    fp = int(np.sum(flagged & ~y))
    fn = int(np.sum(~flagged & y))
    tn = int(np.sum(~flagged & ~y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cost = (fn * costs.false_negative + fp * costs.false_positive) / len(y)
    return DecisionMetrics(
        threshold=float(threshold),
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        flag_rate=float(flagged.mean()),
        cost_per_customer=cost,
    )


def threshold_table(
    y_true: ArrayLike,
    scores: ArrayLike,
    costs: Costs,
    grid: np.ndarray = THRESHOLD_GRID,
) -> pd.DataFrame:
    """Decision metrics for every threshold in `grid`, one row each."""
    rows = [decision_metrics(y_true, scores, float(t), costs).as_dict() for t in grid]
    return pd.DataFrame(rows)


def best_threshold(table: pd.DataFrame, column: str = "cost_per_customer") -> float:
    """Threshold with the lowest cost (or highest F1 if column="f1")."""
    values = table[column].to_numpy()
    position = int(values.argmax() if column == "f1" else values.argmin())
    return float(table["threshold"].iloc[position])


def cost_sensitivity(
    y_valid: ArrayLike,
    valid_scores: ArrayLike,
    y_test: ArrayLike,
    test_scores: ArrayLike,
    ratios: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 8.0),
) -> pd.DataFrame:
    """How the chosen threshold and its test outcomes move as the FN:FP cost ratio changes."""
    rows = []
    for ratio in ratios:
        costs = Costs(false_negative=ratio, false_positive=1.0)
        threshold = best_threshold(threshold_table(y_valid, valid_scores, costs))
        test = decision_metrics(y_test, test_scores, threshold, costs)
        rows.append(
            {
                "cost_ratio_fn_to_fp": ratio,
                "threshold": threshold,
                "precision": test.precision,
                "recall": test.recall,
                "flag_rate": test.flag_rate,
            }
        )
    return pd.DataFrame(rows)
