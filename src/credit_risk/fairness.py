"""Fairness audit across groups with fairlearn.

For a credit model "flagged" means declined or referred. I look at three per-group rates:

- flag rate (selection rate): how often the group is declined. Gaps here are demographic
  parity differences.
- false positive rate: how often good customers in the group are wrongly declined. This is the
  harm to applicants.
- true positive rate: how many of the group's defaulters are caught. Together with the false
  positive rate this gives the equalised odds difference.

Group differences in flag rate are not automatically unfair (the groups' default rates differ),
which is why error-rate gaps are reported alongside them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)

from credit_risk.data import level_order

ArrayLike = np.ndarray | pd.Series

# Four-fifths rule: a group's flag rate below 80% of another's is a common screening signal.
# It comes from US employment guidance and is used here as a heuristic, not a legal test.
RATIO_WARNING = 0.8
MIN_GROUP_SIZE = 100  # rates on smaller groups are too noisy to act on


@dataclass(frozen=True)
class GroupAudit:
    attribute: str
    by_group: pd.DataFrame
    flag_rate_difference: float
    flag_rate_ratio: float
    fpr_difference: float
    equalized_odds_difference: float

    @property
    def needs_review(self) -> bool:
        return self.flag_rate_ratio < RATIO_WARNING

    def summary(self) -> dict[str, float | str | bool]:
        return {
            "attribute": self.attribute,
            "flag_rate_difference": self.flag_rate_difference,
            "flag_rate_ratio": self.flag_rate_ratio,
            "fpr_difference": self.fpr_difference,
            "equalized_odds_difference": self.equalized_odds_difference,
            "needs_review": self.needs_review,
        }


def _default_rate(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.mean(y_true))


def audit_attribute(
    y_true: ArrayLike, y_pred: ArrayLike, groups: pd.Series, min_group_size: int = MIN_GROUP_SIZE
) -> GroupAudit:
    """Per-group rates and disparity summaries for one sensitive attribute.

    Groups smaller than `min_group_size` are shown in the table but excluded from the summary
    differences and ratios, so one tiny group cannot dominate the headline numbers.
    """
    frame = MetricFrame(
        metrics={
            "customers": count,
            "default_rate": _default_rate,
            "flag_rate": selection_rate,
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
        },
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        sensitive_features=groups.to_numpy(),
    )
    by_group = frame.by_group.sort_index(key=lambda levels: level_order(str(groups.name), levels))
    table = by_group.reset_index().rename(columns={"sensitive_feature_0": "group"})
    table["customers"] = table["customers"].astype(int)
    large = table[table["customers"] >= min_group_size]
    keep = groups.isin(large["group"]).to_numpy()
    flag = large["flag_rate"]
    return GroupAudit(
        attribute=str(groups.name),
        by_group=table,
        flag_rate_difference=float(flag.max() - flag.min()),
        flag_rate_ratio=float(flag.min() / flag.max()) if flag.max() > 0 else 1.0,
        fpr_difference=float(
            large["false_positive_rate"].max() - large["false_positive_rate"].min()
        ),
        equalized_odds_difference=float(
            equalized_odds_difference(
                np.asarray(y_true)[keep],
                np.asarray(y_pred)[keep],
                sensitive_features=groups.to_numpy()[keep],
            )
        ),
    )


def audit(
    y_true: ArrayLike, scores: ArrayLike, threshold: float, sensitive: pd.DataFrame
) -> list[GroupAudit]:
    """Audit every column of `sensitive` at the given decision threshold."""
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    return [audit_attribute(y_true, y_pred, sensitive[column]) for column in sensitive.columns]
