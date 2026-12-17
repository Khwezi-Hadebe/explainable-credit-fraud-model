"""SHAP explanations: global feature importance and per-customer reason codes.

SHAP values here are in log-odds. For one customer they add up, together with the base value,
to the model's raw score, so each value says how far that feature pushed this customer's risk
up (positive) or down (negative) compared with an average customer.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from credit_risk.features import FEATURE_DESCRIPTIONS


@dataclass(frozen=True)
class Explanation:
    values: pd.DataFrame  # one row per customer, one column per feature
    base_value: float


@dataclass(frozen=True)
class Reason:
    feature: str
    description: str
    value: float
    impact: float  # SHAP value in log-odds; positive raises the predicted risk


def explain(model: lgb.LGBMClassifier, X: pd.DataFrame) -> Explanation:
    """Exact TreeSHAP values for every row of `X`."""
    explainer = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        raw = explainer.shap_values(X)
    # Older SHAP versions return [class_0, class_1] for binary LightGBM; newer return class 1.
    values = np.asarray(raw[1] if isinstance(raw, list) else raw)
    base = np.atleast_1d(explainer.expected_value)
    return Explanation(
        values=pd.DataFrame(values, columns=X.columns, index=X.index),
        base_value=float(base[-1]),
    )


def global_importance(values: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, largest first."""
    importance = values.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {
            "feature": importance.index,
            "description": [FEATURE_DESCRIPTIONS.get(f, f) for f in importance.index],
            "mean_abs_shap": importance.to_numpy(),
        }
    )


def reason_codes(
    shap_row: pd.Series, feature_row: pd.Series, top_n: int = 4, direction: str = "risk"
) -> list[Reason]:
    """The features that pushed one customer's risk up most (or down, direction="relief").

    These play the role of adverse-action reasons: the answer to "why was I declined?".
    """
    if direction not in {"risk", "relief"}:
        raise ValueError("direction must be 'risk' or 'relief'")
    signed = shap_row if direction == "risk" else -shap_row
    top = signed[signed > 0].sort_values(ascending=False).head(top_n)
    return [
        Reason(
            feature=str(feature),
            description=FEATURE_DESCRIPTIONS.get(str(feature), str(feature)),
            value=float(feature_row[feature]),
            impact=float(shap_row[feature]),
        )
        for feature in top.index
    ]
