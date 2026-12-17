"""Design tokens. Every colour in the dashboard and the report figures comes from this file.

Palette: mint (60%, backgrounds and surfaces), purple (30%, text, headers, the main data
series), mango (10%, calls to action, the chosen threshold and other highlights). Mango is
never used for text on a light background, because its contrast there is too low; text on
mango is deep purple.
"""

from __future__ import annotations

MINT = "#EAF8F1"
MINT_DEEP = "#CDEFE0"
MINT_STRONG = "#7FD8B4"
PURPLE = "#35195E"
PURPLE_SOFT = "#5B3A8E"
PURPLE_MUTED = "#6B6283"
PURPLE_TINT = "#B9A6DA"
MANGO = "#FF9F1C"
MANGO_SOFT = "#FFC46B"
WHITE = "#FFFFFF"

FONT_HEADING = "Space Grotesk"
FONT_BODY = "Inter"


def rgba(hex_colour: str, alpha: float) -> str:
    """A token colour with transparency, for glass surfaces, glows and fills."""
    value = hex_colour.lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha})"


# Series colours: the model under review is purple, the baseline a lighter purple, and the
# highlight (chosen threshold, selected customer) mango.
MODEL_COLOURS = {"lightgbm": PURPLE, "logistic": PURPLE_TINT}
RISK_UP = PURPLE  # SHAP contributions that raise risk
RISK_DOWN = MINT_STRONG  # SHAP contributions that lower risk
