"""Figures 3 and 4: reactivity and self-presentation in relation to anger and happiness.

The disattenuated correlation, slope and intercept of every series follow from the
noise-corrected moments in association_moments.csv (Methods 3.4, Supplementary Note 7.2).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.behaviour_associations import figures
from matched_user.common import holm

# Figure number and file name of each behaviour's figure.
FIGURES = {
    "reactivity": ("fig3", "fig3_reactivity.pdf"),
    "self_presentation": ("fig4", "fig4_self_presentation.pdf"),
}
# A fitted line is starred in the legend when its Holm-adjusted bootstrap p-value is below this
# level (*p < 0.05 in the legends of Figures 3 and 4).
SIGNIFICANCE = 0.05
# Panel letters: anger in the top row, happiness in the bottom row.
LETTERS = {
    ("anger", "x"): "a",
    ("anger", "instagram"): "b",
    ("anger", "x_minus_instagram"): "c",
    ("happiness", "x"): "d",
    ("happiness", "instagram"): "e",
    ("happiness", "x_minus_instagram"): "f",
}


def panel_name(behaviour, emotion, scope):
    """For example fig3c_anger_x_minus_instagram: also the name of the panel's point layer."""
    return f"{FIGURES[behaviour][0]}{LETTERS[emotion, scope]}_{emotion}_{scope}"


def correlations(moments):
    """Slope, intercept and correlation of each series, with the bootstrap p-values of
    association_moments.csv Holm-adjusted within each figure (22 correlations each)."""
    slope = moments.covariance / moments.x_variance
    r = moments.covariance / np.sqrt(moments.x_variance * moments.y_variance)
    result = moments[["behaviour", "emotion", "scope", "series", "accounts"]].copy()
    result["slope"] = slope
    result["intercept_pct"] = 100 * (moments.y_mean - slope * moments.x_mean)
    result["estimate"] = r.clip(-1, 1)
    result[["ci_lo", "ci_hi"]] = moments[["ci_lo", "ci_hi"]]
    result["p_boot"] = moments.p_boot
    for behaviour in FIGURES:
        family = result.behaviour == behaviour
        result.loc[family, "p_holm"] = holm(result.loc[family, "p_boot"])
    return result


def draw(data, output=None, points=None):
    """Draw Figures 3 and 4 from data/ and return the correlations. from_labels.py passes the
    account points (and no output) to render the point layers into data/scatter_layers."""
    fits = correlations(pd.read_csv(data / "association_moments.csv", float_precision="round_trip"))
    ranges = pd.read_csv(data / "line_ranges.csv", float_precision="round_trip").set_index("panel")
    for behaviour, (_, filename) in FIGURES.items():
        panels = {}
        for (emotion, scope), group in fits[fits.behaviour == behaviour].groupby(["emotion", "scope"]):
            panel = panel_name(behaviour, emotion, scope)
            lines = {
                row.series: (
                    row.slope,
                    row.intercept_pct,
                    row.estimate,
                    "*" if row.p_holm < SIGNIFICANCE else "",
                )
                for row in group.itertuples()
            }
            line_range = ranges.loc[panel, ["line_start_pct", "line_end_pct"]].to_numpy(float)
            panels[emotion, scope] = (panel, LETTERS[emotion, scope], line_range, lines)
        path = None if output is None else output / filename
        figures.figure(behaviour, panels, data / "scatter_layers", path, points)
    return fits


def main(data: Path, output: Path) -> None:
    draw(data, output).to_csv(output / "fig3_fig4_correlations.csv", index=False)
