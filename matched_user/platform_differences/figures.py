"""Draw Figure 2 from the platform estimates and the account point layers."""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from matched_user.figure_style import COLOURS, MM, NAMES, STYLE, WIDTH, account_layer, clean, letter, save

# The three bar categories of panel a, left (shares of emotional posts).
CATEGORIES = ("anger", "happiness", "other_emotion")
SUBSETS = {"all": "", "political": "_political", "nonpolitical": "_nonpolitical"}
# Account point layers of panels b and c, in scatter_layers/.
LAYERS = {"anger": "fig2b_anger.png", "happiness": "fig2c_happiness.png"}

# Axis limits, in percent, as in the published figure. Panel a: shares of emotional posts
# (left) and the share of all posts that are emotional (right). Panels b and c: each account's
# share on X and on Instagram, on both axes from -3 to 103 (the same limits as the
# within-platform panels of Figures 3 and 4). Label-corrected shares are not truncated, so they
# can fall below 0% or above 100%; because these are the limits of the published figure, one
# account in each of panels b and c lies outside the plotted range and its marker is not drawn
# (601 of the 602 accounts are shown in each); the estimates include it.
BAR_LIMITS = (0, 75)
EMOTIONAL_LIMITS = (0, 100)
SHARE_LIMITS = (-3, 103)
# Data coordinates (in percent) of the two region labels in panels b and c.
INSTAGRAM_LABEL_AT = (4, 96)
X_LABEL_AT = (99, 3)


def bar_values(estimates):
    """bars[(emotion, platform, subset)] = (estimate, ci_lo, ci_hi), in percent."""
    table = estimates.set_index(["measure", "scope"])
    bars = {}
    for emotion in (*CATEGORIES, "emotional"):
        for subset, suffix in SUBSETS.items():
            for platform in ("x", "instagram"):
                row = table.loc[(emotion + suffix, platform)]
                bars[emotion, platform, subset] = row.estimate, row.ci_lo, row.ci_hi
    return bars


def _subset_points(ax, position, bars, emotion, platform):
    """Political and non-political estimates with their intervals, joined by a dashed line."""
    pv, plo, phi = bars[(emotion, platform, "political")]
    nv, nlo, nhi = bars[(emotion, platform, "nonpolitical")]
    ax.plot([position] * 2, [pv, nv], color=COLOURS["line"], lw=1.2, ls="--", alpha=0.3, zorder=2.5)
    for value, lo, hi, colour in (
        (pv, plo, phi, COLOURS["political"]),
        (nv, nlo, nhi, COLOURS["nonpolitical"]),
    ):
        ax.errorbar(
            position,
            value,
            yerr=[[value - lo], [hi - value]],
            fmt="none",
            ecolor=colour,
            elinewidth=1.2,
            capsize=2.5,
            alpha=0.7,
            zorder=4,
        )
        ax.scatter(position, value, s=60, color=colour, edgecolor="white", lw=1.2, zorder=5)


def _bars(ax, bars, emotions, ylabel):
    """Panel a, left: X solid, Instagram hatched, political and non-political points."""
    x = np.arange(len(emotions))
    width = 0.36
    for i, emotion in enumerate(emotions):
        for offset, platform, hatch in ((-width / 2, "x", None), (width / 2, "instagram", "////")):
            v, lo, hi = bars[(emotion, platform, "all")]
            ax.bar(
                x[i] + offset,
                v,
                width,
                color=COLOURS[emotion],
                alpha=0.6,
                edgecolor="#333",
                linewidth=1.0,
                hatch=hatch,
                zorder=2,
            )
            ax.errorbar(
                x[i] + offset,
                v,
                yerr=[[v - lo], [hi - v]],
                fmt="none",
                ecolor="#333",
                elinewidth=1.2,
                capsize=2.5,
                alpha=0.8,
                zorder=3,
            )
            _subset_points(ax, x[i] + offset, bars, emotion, platform)
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[e] for e in emotions])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*BAR_LIMITS)
    clean(ax)
    handles = [
        Patch(facecolor="gray", alpha=0.6, edgecolor="#333", label="X"),
        Patch(facecolor="gray", alpha=0.6, edgecolor="#333", hatch="////", label="Instagram"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLOURS["political"],
            markersize=6,
            label="Political posts",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=COLOURS["nonpolitical"],
            markersize=6,
            label="Non-political posts",
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper right",
        handlelength=1.4,
        labelspacing=0.3,
        borderaxespad=0.2,
    )


def _emotional(ax, bars):
    """Panel a, right: the share of all posts that are emotional."""
    width = 0.2
    for offset, platform, hatch in ((-width / 2, "x", None), (width / 2, "instagram", "////")):
        v, lo, hi = bars[("emotional", platform, "all")]
        ax.bar(offset, v, width, color="#666", alpha=0.6, edgecolor="#333", lw=1.0, hatch=hatch, zorder=2)
        ax.errorbar(
            offset,
            v,
            yerr=[[v - lo], [hi - v]],
            fmt="none",
            ecolor="#333",
            elinewidth=1.2,
            capsize=2.5,
            alpha=0.8,
            zorder=3,
        )
        _subset_points(ax, offset, bars, "emotional", platform)
    ax.set_ylabel("Emotional posts (%)")
    ax.set_xticks([])
    ax.set_xlim(-0.25, 0.25)
    ax.set_ylim(*EMOTIONAL_LIMITS)
    clean(ax)


def _scatter(ax, layers, points, emotion):
    """Panels b and c: each account's share on Instagram against its share on X."""
    low, high = SHARE_LIMITS
    ax.fill_between(
        [low, high], [low, high], [high, high], color=COLOURS["more_on_instagram"], alpha=0.18, zorder=1, lw=0
    )
    ax.fill_between(
        [low, high], [low, low], [low, high], color=COLOURS["more_on_x"], alpha=0.25, zorder=1, lw=0
    )
    ax.plot([low, high], [low, high], color="white", lw=2, zorder=2)
    ax.text(
        *INSTAGRAM_LABEL_AT,
        "More on Instagram",
        fontsize=5.5,
        style="italic",
        color="#7a3a62",
        ha="left",
        va="top",
        zorder=4,
    )
    ax.text(
        *X_LABEL_AT,
        "More on X",
        fontsize=5.5,
        style="italic",
        color="#333",
        ha="right",
        va="bottom",
        zorder=4,
    )
    ax.set_xlabel(f"{NAMES[emotion]} posts on X (%)")
    ax.set_ylabel(f"{NAMES[emotion]} posts on Instagram (%)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    account_layer(
        ax,
        layers / LAYERS[emotion],
        None if points is None else points[emotion],
        colour=COLOURS[f"{emotion}_points"],
        size=35,
        alpha=0.6,
        linewidth=0.5,
    )
    clean(ax)


def figure2(estimates, layers, path=None, points=None):
    """Draw Figure 2 and save it to `path`. With `points` ({emotion: (x, y)} in percent), first
    render the account layers into `layers`; with no `path`, only the layers are written."""
    bars = bar_values(estimates)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 185 * MM))
        outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1, 1.12], hspace=0.22)
        top = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[0], width_ratios=[5, 1.0], wspace=0.35
        )
        ax_bars = fig.add_subplot(top[0])
        ax_emotional = fig.add_subplot(top[1])
        _bars(ax_bars, bars, CATEGORIES, "Share of emotional posts (%)")
        _emotional(ax_emotional, bars)
        bottom = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.32)
        ax_anger = fig.add_subplot(bottom[0])
        ax_happiness = fig.add_subplot(bottom[1])
        _scatter(ax_anger, layers, points, "anger")
        _scatter(ax_happiness, layers, points, "happiness")
        letter(ax_bars, "a", -0.085, 1.06)
        letter(ax_anger, "b", -0.18, 1.05)
        letter(ax_happiness, "c", -0.18, 1.05)
        if path is None:
            plt.close(fig)
        else:
            save(fig, path)
