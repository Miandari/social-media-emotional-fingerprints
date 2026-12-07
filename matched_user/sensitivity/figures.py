"""Draw Supplementary Figures 4–7 from the subsampling summaries (drawing only)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from matched_user.common import OUTCOMES
from matched_user.figure_style import COLOURS, MM, NAMES, PLATFORM_NAMES, STYLE, WIDTH, clean, letter, save
from matched_user.gap_decomposition.figures import CONTRIBUTION_COLOURS

TERMS = (("self_presentation", "Self-presentation"), ("quote_tweeting", "Quote-tweeting"))
FULL_SAMPLE_LINE = (0, (4, 2.5))  # dashed: the value with every post and account
PREDICTED_LINE = (0, (1, 1.3))  # dotted: the curve the post-sampling noise predicts (S6)


# The same helper is in matched_topic/sensitivity/figures.py.
def _line(ax, x, rows, colour):
    """One sample-size curve: mean line with markers, the central-95% band and a dashed line
    at the full-sample value."""
    ax.fill_between(x, rows.lo, rows.hi, color=colour, alpha=0.2, lw=0, zorder=1)
    ax.axhline(rows.full_sample.iloc[0], color=colour, lw=0.8, ls=FULL_SAMPLE_LINE, zorder=2)
    ax.plot(x, rows["mean"], color=colour, lw=1.2, marker="o", ms=2.4, mec="white", mew=0.4, zorder=3)


# The same helper is in matched_topic/sensitivity/figures.py.
def _handles(series, full_sample_label):
    """Legend handles for the curves, then the dashed full-sample line."""
    handles = [
        Line2D([], [], color=colour, lw=1.2, marker="o", ms=2.4, mec="white", mew=0.4, label=name)
        for name, colour in series
    ]
    return handles + [Line2D([], [], color="#666666", lw=0.8, ls=FULL_SAMPLE_LINE, label=full_sample_label)]


def shares_figure(df, size_column, xlabel, xticks, path, full_sample_label):
    """Supplementary Figures 4 and 5: one panel per platform, anger and happiness."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(PLATFORM_NAMES), figsize=(WIDTH * 2 / 3, 62 * MM), sharey=True)
        x = np.sort(df[size_column].unique())
        pad = 0.03 * (x.max() - x.min())
        top = np.ceil(df.hi.max() / 10) * 10
        for ax, (platform, name), panel in zip(axes, PLATFORM_NAMES.items(), "abc"):
            for emotion in OUTCOMES:
                r = df[(df.emotion == emotion) & (df.platform == platform)].sort_values(size_column)
                _line(ax, x, r, COLOURS[emotion])
            ax.set_xlim(x.min() - pad, x.max() + pad)
            ax.set_xticks(xticks)
            ax.set_xticklabels(list(map(str, xticks)))
            ax.set_ylim(0, top)
            ax.set_xlabel(xlabel)
            ax.set_title(name, fontsize=8, pad=5)
            clean(ax)
            letter(ax, panel, x=-0.2 if panel == "a" else -0.08, y=1.1)
        axes[0].set_ylabel("Share of emotional posts (%)")
        fig.legend(
            handles=_handles([(NAMES[e], COLOURS[e]) for e in OUTCOMES], full_sample_label),
            loc="lower center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.97),
            handlelength=2.2,
            columnspacing=1.6,
        )
        fig.subplots_adjust(wspace=0.12)
        save(fig, path)


def decomposition_figure(df, path, size_column, smallest, xticks, xlabel, full_sample_label, predicted=None):
    """Supplementary Figures 6 and 7: the self-presentation and quote-tweeting contributions.

    `predicted` (Supplementary Figure 6 only) overlays the contributions that the
    post-sampling noise predicts (Supplementary Note 4.3).
    """
    df = df[df[size_column] >= smallest]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 2 / 3, 62 * MM))
        for ax, emotion, panel in zip(axes, OUTCOMES, "ab"):
            ax.axhline(0, color="#999999", lw=0.7, ls=":", zorder=1)
            for term, _ in TERMS:
                colour = CONTRIBUTION_COLOURS[term]
                r = df[(df.emotion == emotion) & (df.quantity == term)].sort_values(size_column)
                _line(ax, r[size_column].to_numpy(), r, colour)
                if predicted is not None:
                    p = predicted[
                        (predicted.emotion == emotion)
                        & (predicted.quantity == term)
                        & (predicted[size_column] >= smallest)
                    ].sort_values(size_column)
                    ax.plot(p[size_column], p.value, color=colour, lw=1.1, ls=PREDICTED_LINE, zorder=4)
            x = np.sort(df[size_column].unique())
            pad = 0.03 * (x.max() - x.min())
            ax.set_xlim(x.min() - pad, x.max() + pad)
            ax.set_xticks(list(xticks))
            ax.set_xlabel(xlabel)
            ax.set_title(NAMES[emotion], fontsize=8, pad=5)
            clean(ax)
            letter(ax, panel, x=-0.2, y=1.1)
        axes[0].set_ylabel("Contribution to the gap (pp)")
        handles = _handles([(name, CONTRIBUTION_COLOURS[term]) for term, name in TERMS], full_sample_label)
        if predicted is not None:
            handles.append(
                Line2D(
                    [],
                    [],
                    color="#666666",
                    lw=1.1,
                    ls=PREDICTED_LINE,
                    label="Predicted from post-sampling noise",
                )
            )
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=2 if predicted is not None else 3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.97),
            handlelength=2.2,
            columnspacing=1.6,
        )
        fig.subplots_adjust(wspace=0.32)
        save(fig, path)
