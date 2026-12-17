"""Summarise the cleaned data: size, class balance and default rate per group."""

from __future__ import annotations

import pandas as pd

from credit_risk.data import SENSITIVE, TARGET, level_order
from credit_risk.markdown import markdown_table


def default_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers and default rate for each level of `column`."""
    grouped = df.groupby(column, observed=True)[TARGET]
    return (
        pd.DataFrame({"customers": grouped.size(), "default_rate": grouped.mean().round(4)})
        .sort_index(key=lambda levels: level_order(column, levels))
        .reset_index()
    )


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
