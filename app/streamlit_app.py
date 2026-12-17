"""Credit risk dashboard: model quality, threshold tuning, customer explanations, fairness.

Reads the artifacts written by `make train`; it never trains or retrains anything.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app import charts
from app.components import (
    decision_badge,
    empty_state,
    hero,
    metric_card,
    reason_list,
)
from app.theme import global_css
from credit_risk.artifacts import RunArtifacts, load_run, run_exists
from credit_risk.config import Settings
from credit_risk.data import SENSITIVE, TARGET
from credit_risk.evaluation import Costs, best_threshold, decision_metrics, threshold_table
from credit_risk.explain import global_importance, reason_codes
from credit_risk.fairness import RATIO_WARNING, audit_attribute

ATTRIBUTE_LABELS = {"sex": "Sex", "age_band": "Age band", "marital_status": "Marital status"}


@st.cache_data(show_spinner="Loading the latest training run")
def cached_run(folder: str) -> RunArtifacts:
    return load_run(Path(folder))


def sidebar_controls(run: RunArtifacts) -> tuple[float, Costs]:
    """Threshold and cost inputs shared by every tab."""
    validated = float(run.metrics["models"]["lightgbm"]["thresholds"]["cost_optimal"])
    if "threshold" not in st.session_state:
        st.session_state.threshold = validated
    st.sidebar.header("Decision settings")
    threshold = st.sidebar.slider(
        "Decline or refer when predicted risk is at least",
        min_value=0.02,
        max_value=0.98,
        step=0.01,
        key="threshold",
    )
    if st.sidebar.button("Reset to validated threshold", width="stretch"):
        st.session_state.pop("threshold")
        st.rerun()
    st.sidebar.caption(f"Chosen on the validation set: {validated:.2f}")
    defaults = run.metrics["costs"]
    cost_fn = st.sidebar.number_input(
        "Cost of a missed default",
        min_value=0.5,
        max_value=50.0,
        value=float(defaults["false_negative"]),
        step=0.5,
    )
    cost_fp = st.sidebar.number_input(
        "Cost of declining a good customer",
        min_value=0.5,
        max_value=50.0,
        value=float(defaults["false_positive"]),
        step=0.5,
    )
    st.sidebar.markdown(
        '<p class="note">Costs are relative. Only their ratio changes which threshold is '
        "cheapest.</p>",
        unsafe_allow_html=True,
    )
    return float(threshold), Costs(cost_fn, cost_fp)


def render_overview(run: RunArtifacts, threshold: float, costs: Costs) -> None:
    models = run.metrics["models"]
    test = run.scored_test
    current = decision_metrics(test[TARGET], test["score_lightgbm"], threshold, costs)
    cols = st.columns(4)
    cards = [
        metric_card(
            "PR-AUC, LightGBM",
            f"{models['lightgbm']['test']['pr_auc']:.3f}",
            f"No skill is {models['lightgbm']['test']['prevalence']:.3f}",
            highlight=True,
        ),
        metric_card(
            "PR-AUC, logistic baseline",
            f"{models['logistic']['test']['pr_auc']:.3f}",
            f"ROC-AUC {models['logistic']['test']['roc_auc']:.3f}",
        ),
        metric_card("Defaulters caught", f"{current.recall:.0%}", f"at threshold {threshold:.2f}"),
        metric_card(
            "Flags that default",
            f"{current.precision:.0%}",
            f"{current.flag_rate:.0%} of customers flagged",
        ),
    ]
    for col, card in zip(cols, cards, strict=True):
        col.markdown(card, unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    scores = {"lightgbm": test["score_lightgbm"], "logistic": test["score_logistic"]}
    left.plotly_chart(charts.pr_curves(test[TARGET], scores, threshold))
    right.plotly_chart(charts.global_drivers(global_importance(run.shap_test)))


def render_threshold(run: RunArtifacts, threshold: float, costs: Costs) -> None:
    test = run.scored_test
    table = threshold_table(test[TARGET], test["score_lightgbm"], costs)
    current = decision_metrics(test[TARGET], test["score_lightgbm"], threshold, costs)
    cheapest = best_threshold(table)
    st.markdown(
        '<p class="note">Lower the threshold and the bank catches more defaulters but declines '
        "more good customers. The official threshold was picked on validation data; this view "
        "lets you explore the trade-off on the test set.</p>",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    cards = [
        metric_card(
            "Cost per customer",
            f"{current.cost_per_customer:.3f}",
            f"Cheapest here at {cheapest:.2f}",
            highlight=True,
        ),
        metric_card("Missed defaults", f"{current.false_negatives:,}", "approved, then defaulted"),
        metric_card("Good customers declined", f"{current.false_positives:,}", "would have repaid"),
        metric_card(
            "Defaults caught",
            f"{current.true_positives:,}",
            f"of {current.true_positives + current.false_negatives:,}",
        ),
    ]
    for col, card in zip(cols, cards, strict=True):
        col.markdown(card, unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    left.plotly_chart(charts.threshold_tradeoff(table, threshold))
    right.plotly_chart(charts.cost_curve(table, threshold))


def _customer_label(test: pd.DataFrame, position: int) -> str:
    customer = int(test["customer_id"].iat[position])
    return f"Customer {customer}  (risk {test['score_lightgbm'].iat[position]:.2f})"


def render_customer(run: RunArtifacts, threshold: float) -> None:
    test = run.scored_test
    order = test["score_lightgbm"].sort_values(ascending=False).index
    view = st.radio(
        "Show",
        ["Highest risk first", "Lowest risk first"],
        horizontal=True,
        label_visibility="collapsed",
    )
    options = list(order if view == "Highest risk first" else order[::-1])
    position = st.selectbox(
        "Pick a test-set customer",
        options,
        format_func=lambda position: _customer_label(test, int(position)),
    )
    if position is None:
        st.markdown(
            '<p class="note">Pick a customer to see their explanation.</p>', unsafe_allow_html=True
        )
        return
    row, shap_row = test.iloc[position], run.shap_test.iloc[position]
    risk = float(row["score_lightgbm"])
    actual = "defaulted" if row[TARGET] == 1 else "repaid"

    left, right = st.columns([2, 3])
    with left:
        st.markdown(
            metric_card(
                "Predicted risk of default",
                f"{risk:.0%}",
                f"Threshold {threshold:.2f}. In reality this customer {actual}.",
                highlight=risk >= threshold,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(decision_badge(risk >= threshold), unsafe_allow_html=True)
        st.subheader("Main reasons for the risk")
        st.markdown(
            reason_list(reason_codes(shap_row, row), "Nothing pushes this customer's risk up."),
            unsafe_allow_html=True,
        )
        st.subheader("In the customer's favour")
        st.markdown(
            reason_list(
                reason_codes(shap_row, row, top_n=3, direction="relief"),
                "Nothing pulls this customer's risk down.",
            ),
            unsafe_allow_html=True,
        )
    right.plotly_chart(charts.customer_contributions(shap_row))


def render_fairness(run: RunArtifacts, threshold: float) -> None:
    test = run.scored_test
    attribute = (
        st.segmented_control(
            "Group by",
            SENSITIVE,
            default=SENSITIVE[0],
            format_func=lambda a: ATTRIBUTE_LABELS.get(a, a),
        )
        or SENSITIVE[0]
    )
    flagged = (test["score_lightgbm"] >= threshold).astype(int)
    result = audit_attribute(test[TARGET], flagged, test[attribute])
    cols = st.columns(3)
    cards = [
        metric_card(
            "Flag-rate ratio",
            f"{result.flag_rate_ratio:.2f}",
            f"Review if below {RATIO_WARNING}",
            highlight=result.needs_review,
        ),
        metric_card(
            "Flag-rate gap", f"{result.flag_rate_difference:.1%}", "largest minus smallest group"
        ),
        metric_card(
            "Equalised odds gap",
            f"{result.equalized_odds_difference:.1%}",
            "largest error-rate gap",
        ),
    ]
    for col, card in zip(cols, cards, strict=True):
        col.markdown(card, unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([3, 2])
    left.plotly_chart(charts.group_rates(result.by_group))
    with right:
        st.dataframe(
            result.by_group,
            hide_index=True,
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(format="percent")
                for c in ("default_rate", "flag_rate", "true_positive_rate", "false_positive_rate")
            },
        )
        st.markdown(
            '<p class="note">Sex, age and marital status are not model inputs. Gaps can still '
            "appear through correlated features, and because default rates differ between "
            "groups. Groups under 100 customers are shown but left out of the gap figures.</p>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="Explainable credit risk", layout="wide")
    st.markdown(global_css(), unsafe_allow_html=True)
    st.markdown(
        hero(
            "Explainable credit risk",
            "A LightGBM default model for a credit card book, with a threshold set from the cost "
            "of each mistake, reasons for every decision and a fairness check across groups.",
            "UCI credit card default data, held-out test set",
        ),
        unsafe_allow_html=True,
    )
    st.write("")
    folder = Settings.from_env().artifacts_dir
    if not run_exists(folder):
        st.markdown(
            empty_state("No trained model found yet.", "make data && make train"),
            unsafe_allow_html=True,
        )
        return
    run = cached_run(str(folder))
    threshold, costs = sidebar_controls(run)
    overview, tuning, customer, fairness = st.tabs(
        ["Overview", "Threshold", "Explain a customer", "Fairness"]
    )
    with overview:
        render_overview(run, threshold, costs)
    with tuning:
        render_threshold(run, threshold, costs)
    with customer:
        render_customer(run, threshold)
    with fairness:
        render_fairness(run, threshold)


main()
