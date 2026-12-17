"""Small HTML building blocks for the dashboard. Pure functions, so they are unit-tested."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from credit_risk.explain import Reason


def hero(title: str, body: str, pill: str) -> str:
    return (
        f'<div class="hero"><span class="pill">{escape(pill)}</span>'
        f"<h1>{escape(title)}</h1><p>{escape(body)}</p></div>"
    )


def metric_card(label: str, value: str, caption: str = "", highlight: bool = False) -> str:
    css = "glass highlight" if highlight else "glass"
    return (
        f'<div class="{css}"><div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div>'
        f'<div class="metric-caption">{escape(caption)}</div></div>'
    )


def decision_badge(flagged: bool) -> str:
    if flagged:
        return '<span class="decision flag">Decline or refer</span>'
    return '<span class="decision pass">Approve</span>'


def format_value(feature: str, value: float) -> str:
    """Show amounts with separators, shares as percentages and statuses as months late."""
    if feature.startswith("pay_status_"):
        months = int(value)
        if months <= 0:
            return "on time"
        return f"{months} month late" if months == 1 else f"{months} months late"
    if feature.startswith(("utilisation", "payment_ratio", "bill_trend")):
        return f"{value:.0%}"
    if feature.startswith("education_"):
        return "yes" if value else "no"
    if feature in {"max_months_late", "months_with_late_payment"}:
        return f"{int(value)}"
    return f"NT${value:,.0f}"


def reason_list(reasons: Sequence[Reason], empty_message: str) -> str:
    if not reasons:
        return f'<p class="note">{escape(empty_message)}</p>'
    items = "".join(
        f"<li><span>{escape(r.description)}: {escape(format_value(r.feature, r.value))}</span>"
        f'<span class="impact">{r.impact:+.2f}</span></li>'
        for r in reasons
    )
    return f'<ul class="reasons">{items}</ul>'


def empty_state(message: str, command: str) -> str:
    return f'<div class="empty">{escape(message)} Run <code>{escape(command)}</code>.</div>'
