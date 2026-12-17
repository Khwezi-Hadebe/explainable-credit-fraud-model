import pandas as pd
import plotly.graph_objects as go
import pytest

from app import charts
from app.components import decision_badge, empty_state, format_value, metric_card, reason_list
from app.theme import plotly_layout, streamlit_flags
from credit_risk.explain import Reason
from credit_risk.theme import MANGO, rgba


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("pay_status_1", 2, "2 months late"),
        ("pay_status_2", 1, "1 month late"),
        ("pay_status_3", -1, "on time"),
        ("utilisation_recent", 0.456, "46%"),
        ("education_university", 1, "yes"),
        ("months_with_late_payment", 3, "3"),
        ("credit_limit", 50_000, "NT$50,000"),
    ],
)
def test_format_value_reads_naturally(feature: str, value: float, expected: str) -> None:
    assert format_value(feature, value) == expected


def test_html_is_escaped() -> None:
    card = metric_card("<b>label</b>", "1", "caption")
    assert "<b>label</b>" not in card and "&lt;b&gt;" in card
    assert "make train" in empty_state("Nothing yet.", "make train")


def test_reason_list_and_badges() -> None:
    reasons = [Reason("pay_status_1", "Repayment status, Sep", 2, 1.2)]
    html = reason_list(reasons, "none")
    assert "2 months late" in html and "+1.20" in html
    assert "none" in reason_list([], "none")
    assert "Decline" in decision_badge(True) and "Approve" in decision_badge(False)


def test_theme_flags_and_layout_use_tokens() -> None:
    assert f"--theme.primaryColor={MANGO}" in streamlit_flags()
    layout = plotly_layout(yaxis={"title": "Share"})
    assert layout["yaxis"]["title"] == "Share" and "gridcolor" in layout["yaxis"]
    assert rgba("#FF9F1C", 0.5) == "rgba(255, 159, 28, 0.5)"


def test_charts_build_figures() -> None:
    y = pd.Series([0, 1, 0, 1, 0, 0])
    scores = {"lightgbm": pd.Series([0.1, 0.8, 0.3, 0.6, 0.2, 0.4])}
    assert isinstance(charts.pr_curves(y, scores, 0.5), go.Figure)
    shap_row = pd.Series({"credit_limit": -0.3, "pay_status_1": 0.9})
    fig = charts.customer_contributions(shap_row)
    assert list(fig.data[0].y)[-1] == "Repayment status, Sep"  # largest contribution on top
    groups = pd.DataFrame(
        {"group": ["a", "b"], "flag_rate": [0.4, 0.5], "false_positive_rate": [0.3, 0.35]}
    )
    assert len(charts.group_rates(groups).data) == 2
