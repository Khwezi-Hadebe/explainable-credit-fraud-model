"""Streamlit and Plotly styling built from the design tokens in `credit_risk.theme`.

Run `python -m app.theme` to print the matching Streamlit theme flags; the Makefile passes them
to `streamlit run`, so the widget colours follow the same tokens as the custom CSS.
"""

from __future__ import annotations

from typing import Any

from credit_risk.theme import (
    FONT_BODY,
    FONT_HEADING,
    MANGO,
    MANGO_SOFT,
    MINT,
    MINT_DEEP,
    PURPLE,
    PURPLE_MUTED,
    PURPLE_SOFT,
    WHITE,
    rgba,
)


def streamlit_flags() -> list[str]:
    return [
        "--theme.base=light",
        f"--theme.primaryColor={MANGO}",
        f"--theme.backgroundColor={MINT}",
        f"--theme.secondaryBackgroundColor={MINT_DEEP}",
        f"--theme.textColor={PURPLE}",
    ]


def plotly_layout(**overrides: Any) -> dict[str, Any]:
    """Shared Plotly layout: transparent background, palette fonts, light grid."""
    layout: dict[str, Any] = {
        "paper_bgcolor": rgba(WHITE, 0),
        "plot_bgcolor": rgba(WHITE, 0.55),
        "font": {"family": f"{FONT_BODY}, sans-serif", "color": PURPLE, "size": 13},
        "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
        "xaxis": {"gridcolor": MINT_DEEP, "zeroline": False},
        "yaxis": {"gridcolor": MINT_DEEP, "zeroline": False},
        "legend": {"orientation": "h", "y": -0.2},
        "hoverlabel": {"bgcolor": WHITE, "font": {"color": PURPLE}},
    }
    for key, value in overrides.items():
        if key in ("xaxis", "yaxis") and isinstance(value, dict):
            layout[key] = {**layout[key], **value}  # keep the grid styling, add the override
        else:
            layout[key] = value
    return layout


def global_css() -> str:
    """Fonts, gradient hero, glass cards and small transitions."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: '{FONT_BODY}', sans-serif; }}
h1, h2, h3, h4 {{ font-family: '{FONT_HEADING}', sans-serif; color: {PURPLE}; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
.stApp {{ background: radial-gradient(1200px 500px at 90% -10%, {rgba(MANGO, 0.10)}, transparent 60%), linear-gradient(180deg, {MINT} 0%, {MINT_DEEP} 140%); }}
.hero {{
  background: linear-gradient(135deg, {PURPLE} 0%, {PURPLE_SOFT} 65%, {MANGO} 170%);
  border-radius: 24px; padding: 2rem 2.25rem; color: {MINT};
  box-shadow: 0 18px 40px -18px {rgba(PURPLE, 0.55)};
}}
.hero h1 {{ color: {WHITE}; margin: 0 0 .4rem 0; font-size: 2.1rem; }}
.hero p {{ color: {MINT_DEEP}; margin: 0; max-width: 68ch; line-height: 1.55; }}
.pill {{
  display: inline-block; padding: .22rem .75rem; border-radius: 999px; font-size: .78rem;
  background: {rgba(MANGO, 0.18)}; color: {MANGO_SOFT}; border: 1px solid {rgba(MANGO, 0.5)};
  margin-bottom: .8rem; font-weight: 500;
}}
.glass {{
  background: {rgba(WHITE, 0.66)}; backdrop-filter: blur(10px);
  border: 1px solid {rgba(PURPLE, 0.08)}; border-radius: 18px; padding: 1.1rem 1.25rem;
  box-shadow: 0 8px 24px -16px {rgba(PURPLE, 0.35)}; height: 100%;
  transition: transform .18s ease, box-shadow .18s ease;
}}
.glass:hover {{ transform: translateY(-2px); box-shadow: 0 14px 30px -14px {rgba(MANGO, 0.45)}; }}
.glass.highlight {{ border: 1px solid {rgba(MANGO, 0.65)}; box-shadow: 0 0 0 3px {rgba(MANGO, 0.15)}, 0 8px 24px -16px {rgba(PURPLE, 0.35)}; }}
.metric-label {{ color: {PURPLE_MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }}
.metric-value {{ font-family: '{FONT_HEADING}', sans-serif; font-size: 1.95rem; color: {PURPLE}; line-height: 1.2; margin: .15rem 0; }}
.metric-caption {{ color: {PURPLE_MUTED}; font-size: .85rem; }}
.decision {{ display: inline-block; padding: .3rem .85rem; border-radius: 999px; font-weight: 600; font-size: .9rem; }}
.decision.flag {{ background: {MANGO}; color: {PURPLE}; }}
.decision.pass {{ background: {MINT_DEEP}; color: {PURPLE}; }}
.reasons {{ list-style: none; padding: 0; margin: .4rem 0 0 0; }}
.reasons li {{ display: flex; justify-content: space-between; gap: 1rem; padding: .55rem .2rem; border-bottom: 1px solid {rgba(PURPLE, 0.08)}; }}
.reasons .impact {{ font-family: '{FONT_HEADING}', sans-serif; color: {PURPLE_SOFT}; white-space: nowrap; }}
.empty {{ border: 1px dashed {PURPLE_MUTED}; border-radius: 18px; padding: 1.4rem; color: {PURPLE_SOFT}; background: {rgba(WHITE, 0.5)}; }}
.empty code {{ color: {PURPLE}; background: {rgba(MANGO, 0.18)}; padding: .1rem .35rem; border-radius: 6px; }}
.note {{ color: {PURPLE_MUTED}; font-size: .88rem; line-height: 1.5; }}
.stButton > button {{ border-radius: 12px; font-weight: 600; transition: transform .15s ease; }}
.stButton > button:hover {{ transform: translateY(-1px); }}
.stTabs [data-baseweb="tab"] {{ font-family: '{FONT_HEADING}', sans-serif; font-size: 1rem; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {rgba(WHITE, 0.7)}, {rgba(MINT_DEEP, 0.7)}); }}
</style>
"""


if __name__ == "__main__":
    print(" ".join(streamlit_flags()))
