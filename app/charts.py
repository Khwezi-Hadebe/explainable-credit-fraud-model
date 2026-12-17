"""Plotly figures for the dashboard. Each takes plain data and returns a figure."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve

from app.theme import plotly_layout
from credit_risk.features import FEATURE_DESCRIPTIONS
from credit_risk.theme import (
    MANGO,
    MODEL_COLOURS,
    PURPLE,
    PURPLE_MUTED,
    PURPLE_SOFT,
    PURPLE_TINT,
    RISK_DOWN,
    RISK_UP,
    rgba,
)

MODEL_LABELS = {"lightgbm": "LightGBM", "logistic": "Logistic regression"}


def pr_curves(y_true: pd.Series, scores: dict[str, pd.Series], threshold: float) -> go.Figure:
    """Precision-recall curves for each model, with the current threshold marked."""
    fig = go.Figure()
    for name, score in scores.items():
        precision, recall, thresholds = precision_recall_curve(y_true, score)
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=MODEL_LABELS.get(name, name),
                line={"color": MODEL_COLOURS.get(name, PURPLE_SOFT), "width": 3},
            )
        )
        if name == "lightgbm":
            at = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - threshold))
            fig.add_trace(
                go.Scatter(
                    x=[recall[at]],
                    y=[precision[at]],
                    mode="markers",
                    name="Current threshold",
                    marker={"color": MANGO, "size": 14, "line": {"color": PURPLE, "width": 2}},
                )
            )
    fig.add_hline(
        y=float(y_true.mean()),
        line={"color": PURPLE_MUTED, "dash": "dash"},
        annotation_text="No skill",
        annotation_position="bottom right",
    )
    fig.update_layout(
        **plotly_layout(
            title="Precision and recall on the test set",
            height=380,
            xaxis={"title": "Recall: share of defaulters caught", "range": [0, 1]},
            yaxis={"title": "Precision: share of flags that default", "range": [0, 1.02]},
        )
    )
    return fig


def threshold_tradeoff(table: pd.DataFrame, threshold: float) -> go.Figure:
    """Precision, recall and flag rate across thresholds, current threshold highlighted."""
    fig = go.Figure()
    series = {"precision": PURPLE, "recall": PURPLE_TINT, "flag_rate": PURPLE_SOFT}
    for column, colour in series.items():
        fig.add_trace(
            go.Scatter(
                x=table["threshold"],
                y=table[column],
                mode="lines",
                name=column.replace("_", " ").capitalize(),
                line={
                    "color": colour,
                    "width": 3,
                    "dash": "dot" if column == "flag_rate" else "solid",
                },
            )
        )
    fig.add_vline(x=threshold, line={"color": MANGO, "width": 3})
    fig.update_layout(
        **plotly_layout(
            title="What each threshold means",
            height=360,
            xaxis={"title": "Threshold", "range": [0, 1]},
            yaxis={"title": "Share", "range": [0, 1.02]},
        )
    )
    return fig


def cost_curve(table: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=table["threshold"],
            y=table["cost_per_customer"],
            mode="lines",
            name="Cost",
            line={"color": PURPLE, "width": 3},
            fill="tozeroy",
            fillcolor=rgba(PURPLE_SOFT, 0.1),
        )
    )
    fig.add_vline(x=threshold, line={"color": MANGO, "width": 3})
    fig.update_layout(
        **plotly_layout(
            title="Expected cost per customer",
            height=360,
            showlegend=False,
            xaxis={"title": "Threshold", "range": [0, 1]},
            yaxis={"title": "Cost (relative units)"},
        )
    )
    return fig


def customer_contributions(shap_row: pd.Series, top_n: int = 10) -> go.Figure:
    """Horizontal bars of the largest SHAP contributions for one customer."""
    top = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index).head(top_n)[::-1]
    fig = go.Figure(
        go.Bar(
            x=top.to_numpy(),
            y=[FEATURE_DESCRIPTIONS.get(str(f), str(f)) for f in top.index],
            orientation="h",
            marker={"color": [RISK_UP if v > 0 else RISK_DOWN for v in top]},
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **plotly_layout(
            title="Why this score: SHAP contributions (log-odds)",
            height=420,
            showlegend=False,
            xaxis={
                "title": "Pushes risk down  |  pushes risk up",
                "zeroline": True,
                "zerolinecolor": PURPLE_MUTED,
            },
        )
    )
    return fig


def global_drivers(importance: pd.DataFrame, top_n: int = 10) -> go.Figure:
    top = importance.head(top_n)[::-1]
    fig = go.Figure(
        go.Bar(
            x=top["mean_abs_shap"],
            y=top["description"],
            orientation="h",
            marker={"color": PURPLE_SOFT},
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        **plotly_layout(
            title="What drives the score overall (mean |SHAP|)",
            height=380,
            showlegend=False,
        )
    )
    return fig


def group_rates(by_group: pd.DataFrame) -> go.Figure:
    """Flag rate and false positive rate per group."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=by_group["group"], y=by_group["flag_rate"], name="Flag rate", marker={"color": PURPLE}
        )
    )
    fig.add_trace(
        go.Bar(
            x=by_group["group"],
            y=by_group["false_positive_rate"],
            name="Good customers wrongly flagged",
            marker={"color": MANGO},
        )
    )
    fig.update_layout(
        **plotly_layout(
            title="Outcomes by group at the current threshold",
            height=380,
            barmode="group",
            yaxis={"title": "Share", "tickformat": ".0%"},
        )
    )
    return fig
