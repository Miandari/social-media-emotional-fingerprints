"""Draw Figures 3 and 4 from the fitted lines and the account point layers."""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from matched_user.figure_style import COLOURS, MM, NAMES, STYLE, WIDTH, account_layer, clean, letter, save

# Fitted series: name, line style, line width, in drawing order.
SERIES = (
    ("all", "-", 2.0),
    ("political", "--", 1.6),
    ("nonpolitical", "--", 1.6),
    ("no_quote_tweets", "-", 2.0),
)
# The same wording in every panel, so the Instagram panels do not read differently. The
# quote-tweet series drops an account's quote-tweets from both axes and recomputes the
# relationship on what is left, so the label says that rather than abbreviating it.
SERIES_LABELS = {
    "all": "All posts",
    "political": "Political",
    "nonpolitical": "Non-political",
    "no_quote_tweets": "Quote tweets removed",
}
SERIES_COLOURS = {
    "all": COLOURS["x"],
    "political": COLOURS["political"],
    "nonpolitical": COLOURS["nonpolitical"],
    "no_quote_tweets": COLOURS["no_quote_tweets"],
}

# Axis titles: Figure 3 shows reactivity and Figure 4 self-presentation.
TITLES = {"reactivity": "Reactivity", "self_presentation": "Self-presentation"}

# Axis limits. The within-platform panels (a, b, d, e) show shares from -3% to 103%. The X − Instagram
# panels (c, f) are in percentage points; their limits are the account range of an earlier run, rounded
# outward to whole percentage points so that no single account's value is released. The x-axis depends on
# the behaviour (Figure 3 or 4), the y-axis on the emotion. Label-corrected shares are not truncated, so
# they can fall below 0% or above 100%. Because the limits are fixed, a few accounts lie outside the plotted
# range and their markers are not drawn (none in 3c and 3f, one or two in each other panel; in 4a, 4c, 4d
# and 4f the one marker outside is centred so close to the frame that part of it shows). A fitted line is
# cut where its end in line_ranges.csv lies outside the x-limits (the start in 3a, 3b, 3d, 3e, 4b and 4e,
# the end in 4c and 4f); the non-political line of 4a also leaves through the bottom.
SHARE_LIMITS = (-3, 103)
DIFFERENCE_X_LIMITS = {
    "reactivity": (-47, 92),
    "self_presentation": (-81, 55),
}
DIFFERENCE_Y_LIMITS = {
    "anger": (-48, 79),
    "happiness": (-90, 42),
}

# Account markers: size in points squared, opacity and white edge width.
MARKER_SIZE, MARKER_ALPHA, MARKER_EDGE = 14, 0.35, 0.3


def _panel(ax, panel, *, layers, points, xlabel, ylabel, colour, instagram, xlim, ylim):
    name, panel_letter, line_range, lines = panel
    ax.set(xlim=xlim, ylim=ylim)
    account_layer(
        ax,
        layers / f"{name}.png",
        None if points is None else points[name],
        colour=colour,
        size=MARKER_SIZE,
        alpha=MARKER_ALPHA,
        linewidth=MARKER_EDGE,
    )
    handles = []
    for series, style, width in SERIES:
        if series not in lines:
            continue
        slope, intercept, r, star = lines[series]
        ax.plot(
            line_range,
            slope * line_range + intercept,
            color=SERIES_COLOURS[series],
            ls=style,
            lw=width,
            zorder=5 if series == "no_quote_tweets" else 4,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=SERIES_COLOURS[series],
                lw=width,
                ls=style,
                label=f"{SERIES_LABELS[series]} (r = {r:+.2f}){star}",
            )
        )
    if instagram:
        handles.append(Line2D([0], [0], color="none", label="no quote tweets on Instagram"))
    # The legend lives in a strip above the axes, never on the points.
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        ncol=1,
        frameon=False,
        fontsize=5.5,
        labelspacing=0.25,
        handlelength=1.6,
        borderaxespad=0.0,
        handletextpad=0.5,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    clean(ax)
    letter(ax, panel_letter, -0.24, 1.46)


def figure(behaviour, panels, layers, path=None, points=None):
    """Draw Figure 3 (`behaviour` "reactivity") or 4 ("self_presentation") and save it to `path`.

    panels[(emotion, scope)] = (panel name, panel letter, x-range of the lines in percent,
    {series: (slope, intercept in percent, r, "*" if the Holm-adjusted p < 0.05, else "")}),
    as defined in analysis.py. With `points` ({panel name: (x, y)} in percent), first render the
    account layers into `layers`; with no `path`, only the layers are written.
    """
    title = TITLES[behaviour]
    columns = (
        ("x", f"{title} on X (%)", COLOURS["x"]),
        ("instagram", f"{title} on Instagram (%)", COLOURS["instagram"]),
        ("x_minus_instagram", f"Δ {title.lower()} (pp)", COLOURS["x_minus_instagram"]),
    )
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 140 * MM))
        grid = gridspec.GridSpec(2, 3, figure=fig, hspace=0.95, wspace=0.42)
        for row, emotion in enumerate(("anger", "happiness")):
            for column, (scope, xlabel, colour) in enumerate(columns):
                ax = fig.add_subplot(grid[row, column])
                if scope == "x_minus_instagram":
                    ylabel = f"Δ {NAMES[emotion].lower()} posts (pp)"
                    xlim, ylim = DIFFERENCE_X_LIMITS[behaviour], DIFFERENCE_Y_LIMITS[emotion]
                else:
                    ylabel = f"{NAMES[emotion]} posts (%)"
                    xlim, ylim = SHARE_LIMITS, SHARE_LIMITS
                _panel(
                    ax,
                    panels[(emotion, scope)],
                    layers=layers,
                    points=points,
                    xlabel=xlabel,
                    ylabel=ylabel,
                    colour=colour,
                    instagram=scope == "instagram",
                    xlim=xlim,
                    ylim=ylim,
                )
        if path is None:
            plt.close(fig)
        else:
            save(fig, path)
