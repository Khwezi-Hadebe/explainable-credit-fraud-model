"""Turn cleaned customer records into the numeric feature matrix the models use.

Sex, age and marital status are deliberately left out of the features. They stay in the data
only so the fairness audit can compare outcomes across those groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk.data import BILL_AMOUNT, PAY_AMOUNT, PAY_STATUS

EDUCATION_DUMMIES = {
    "education_university": "university",
    "education_high_school": "high_school",
    "education_other": "other",
}  # graduate school is the reference level

ENGINEERED = [
    "utilisation_recent",
    "utilisation_avg",
    "max_months_late",
    "months_with_late_payment",
    "payment_ratio_recent",
    "payment_ratio_avg",
    "bill_trend",
]

FEATURES = [
    "credit_limit",
    *EDUCATION_DUMMIES,
    *PAY_STATUS,
    *BILL_AMOUNT,
    *PAY_AMOUNT,
    *ENGINEERED,
]

# Plain-language names used for reason codes and charts.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "credit_limit": "Credit limit",
    "education_university": "Education: university",
    "education_high_school": "Education: high school",
    "education_other": "Education: other",
    **{
        f"pay_status_{m}": f"Repayment status, {month}"
        for m, month in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"], strict=True)
    },
    **{
        f"bill_amount_{m}": f"Statement balance, {month}"
        for m, month in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"], strict=True)
    },
    **{
        f"pay_amount_{m}": f"Amount paid, {month}"
        for m, month in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"], strict=True)
    },
    "utilisation_recent": "Latest balance as share of limit",
    "utilisation_avg": "Average balance as share of limit",
    "max_months_late": "Worst repayment delay (months)",
    "months_with_late_payment": "Months with a late payment",
    "payment_ratio_recent": "Latest payment as share of previous bill",
    "payment_ratio_avg": "Average payment as share of previous bill",
    "bill_trend": "Balance growth over six months, as share of limit",
}


def _payment_ratio(paid: pd.Series, previous_bill: pd.Series) -> pd.Series:
    """Share of the previous statement that was paid, capped at 1.5.

    A zero or negative previous bill means nothing was owed, which counts as fully paid.
    """
    owed = previous_bill.where(previous_bill > 0)
    ratio = (paid / owed).fillna(1.0)
    return ratio.clip(lower=0.0, upper=1.5)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the engineered behaviour features added."""
    out = df.copy()
    limit = out["credit_limit"]
    bills = out[BILL_AMOUNT]
    statuses = out[PAY_STATUS]

    out["utilisation_recent"] = out["bill_amount_1"] / limit
    out["utilisation_avg"] = bills.mean(axis=1) / limit
    # Status -2 and -1 (no use, paid in full) and 0 (revolving) all mean "not late".
    out["max_months_late"] = statuses.max(axis=1).clip(lower=0)
    out["months_with_late_payment"] = (statuses > 0).sum(axis=1)
    # A payment in month m settles the statement of month m + 1.
    ratios = [
        _payment_ratio(out[f"pay_amount_{m}"], out[f"bill_amount_{m + 1}"]) for m in range(1, 6)
    ]
    out["payment_ratio_recent"] = ratios[0]
    out["payment_ratio_avg"] = pd.concat(ratios, axis=1).mean(axis=1)
    out["bill_trend"] = (out["bill_amount_1"] - out["bill_amount_6"]) / limit
    return out


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs only, as float64, in a fixed column order."""
    out = engineer(df)
    for column, level in EDUCATION_DUMMIES.items():
        out[column] = (out["education"] == level).astype(int)
    matrix = out[FEATURES].astype(np.float64)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    return matrix
