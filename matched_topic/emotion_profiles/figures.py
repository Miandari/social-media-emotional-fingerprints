"""Draw Figure 1 from the platform profiles (drawing only)."""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from matched_topic.common import PLATFORMS
from matched_topic.figure_style import (
    COLOURS,
    HATCHES,
    MM,
    NAMES,
    PLATFORM_NAMES,
    STYLE,
    WIDTH,
    clean,
    letter,
    save,
)

CATEGORIES = ("anger", "happiness", "other_emotion")  # panel a; panel b shows "emotional"
SHARE_AXIS_TOP = 75  # panel a, % of emotional posts; above every interval
EMOTIONAL_AXIS_TOP = 100  # panel b, % of all posts


def _interval(ax, x, value, lo, hi):
    ax.errorbar(
        x,
        value,
        yerr=[[value - lo], [hi - value]],
        fmt="none",
        ecolor="#333",
        elinewidth=1.2,
        capsize=2.5,
        alpha=0.8,
        zorder=3,
    )


def fig1(profiles, path):
    """a, anger, happiness and other emotions as shares of emotional posts on each platform,
    averaged over topics; b, the share of all posts that are emotional. Bars are topic means and
    error bars their 95% intervals (columns estimate, ci_lo, ci_hi of fig1_platform_profiles.csv)."""
    profile = profiles.set_index(["measure", "platform"])

    def bar(measure, platform):
        return profile.loc[(measure, platform), ["estimate", "ci_lo", "ci_hi"]]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 74 * MM))
        grid = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[5, 1.15], wspace=0.32)
        ax = fig.add_subplot(grid[0])
        axr = fig.add_subplot(grid[1])
        x = np.arange(len(CATEGORIES))
        width = 0.26
        for j, platform in enumerate(PLATFORMS):
            for i, emotion in enumerate(CATEGORIES):
                value, lo, hi = bar(emotion, platform)
                ax.bar(
                    x[i] + (j - 1) * width,
                    value,
                    width,
                    color=COLOURS[emotion],
                    alpha=0.6,
                    edgecolor="#333",
                    lw=1.0,
                    hatch=HATCHES[platform],
                    zorder=2,
                )
                _interval(ax, x[i] + (j - 1) * width, value, lo, hi)
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[e] for e in CATEGORIES])
        ax.set_ylabel("Share of emotional posts (%)")
        ax.set_ylim(0, SHARE_AXIS_TOP)
        clean(ax)
        ax.legend(
            handles=[
                Patch(
                    facecolor="gray", alpha=0.6, edgecolor="#333", hatch=HATCHES[p], label=PLATFORM_NAMES[p]
                )
                for p in PLATFORMS
            ],
            frameon=False,
            loc="upper right",
            handlelength=1.6,
            labelspacing=0.3,
            borderaxespad=0.2,
        )
        for j, platform in enumerate(PLATFORMS):
            value, lo, hi = bar("emotional", platform)
            axr.bar(
                j,
                value,
                0.62,
                color="#666",
                alpha=0.6,
                edgecolor="#333",
                lw=1.0,
                hatch=HATCHES[platform],
                zorder=2,
            )
            _interval(axr, j, value, lo, hi)
        axr.set_xticks(range(3))
        axr.set_xticklabels(["X", "Bluesky", "IG"])
        axr.set_ylabel("Emotional posts (%)")
        axr.set_ylim(0, EMOTIONAL_AXIS_TOP)
        clean(axr)
        letter(ax, "a", -0.085, 1.06)
        letter(axr, "b", -0.42, 1.06)
        save(fig, path)
