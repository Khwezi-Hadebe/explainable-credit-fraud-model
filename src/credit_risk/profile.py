"""Summarise the cleaned data: size, class balance and default rate per group."""

from __future__ import annotations

import pandas as pd

from credit_risk.data import AGE_LABELS, SENSITIVE, TARGET
from credit_risk.markdown import markdown_table


def default_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers and default rate for each level of `column`."""
    grouped = df.groupby(column, observed=True)[TARGET]
    return (
        pd.DataFrame({"customers": grouped.size(), "default_rate": grouped.mean().round(4)})
        .sort_index(key=_level_order)
        .reset_index()
    )


def _level_order(levels: pd.Index) -> pd.Index:
    """Age bands sort youngest first; every other column sorts alphabetically."""
    if levels.name == "age_band":
        return pd.Index([AGE_LABELS.index(level) for level in levels])
    return levels


def profile_markdown(df: pd.DataFrame) -> str:
    """A short Markdown report of the class balance and group default rates."""
    lines = [
        "# Data profile",
        "",
        f"- Customers: {len(df):,}",
        f"- Defaults: {int(df[TARGET].sum()):,} ({df[TARGET].mean():.1%})",
        f"- Non-defaults per default: {(1 - df[TARGET].mean()) / df[TARGET].mean():.1f}",
        "",
    ]
    for column in [*SENSITIVE, "education"]:
        table = markdown_table(default_rate_by(df, column))
        lines += [f"## Default rate by {column}", "", table, ""]
    return "\n".join(lines)
