"""Draw Figure 5 from the Supplementary Table 2 estimates and intervals (drawing only)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from matched_user.common import OUTCOMES
from matched_user.figure_style import COLOURS, MM, NAMES, STYLE, WIDTH, letter, save

# Panel b rows, top to bottom.
QUANTITY_ORDER = [
    "gap",
    "total_contribution",
    "nonquote_reactivity",
    "quote_tweeting",
    "self_presentation",
    "residual",
]
QUANTITY_LABELS = {
    "gap": "Observed gap",
    "total_contribution": "Total contribution",
    "nonquote_reactivity": "Reactivity (non-quote)",
    "quote_tweeting": "Quote-tweeting",
    "self_presentation": "Self-presentation",
    "residual": "Residual (α)",
}
# Also used by Supplementary Figures 6 and 7.
CONTRIBUTION_COLOURS = dict(
    nonquote_reactivity="#E08214", quote_tweeting="#009E73", self_presentation="#8073AC", residual="#BDBDBD"
)
STACKED = ["nonquote_reactivity", "quote_tweeting", "self_presentation", "residual"]
EMOTION_COLOURS = {emotion: COLOURS[f"{emotion}_points"] for emotion in OUTCOMES}
# Panel a labels: a value smaller than this in absolute size (pp) would print as "+0.0" or
# "-0.0", so its callout reads "0.0".
UNSIGNED_ZERO_BELOW = 0.05
# Panel a: a bar segment at least this wide (pp) has room for its value printed inside it.
INSIDE_LABEL_MIN_WIDTH = 1.6


def _pivot(table):
    """Estimates and intervals indexed by emotion, with columns (statistic, quantity)."""
    return table[table.emotion.isin(OUTCOMES)].pivot_table(
        index="emotion", columns="quantity", values=["estimate", "ci_lo", "ci_hi"]
    )


def _not_significant(d, emotion, quantity):
    return d.loc[emotion, ("ci_lo", quantity)] <= 0 <= d.loc[emotion, ("ci_hi", quantity)]


def _panel_a(ax, d):
    """The contributions and the residual stacked to the observed gap, one bar per emotion."""
    rows = {"anger": 1.0, "happiness": 0.0}
    height = 0.5
    for emotion in OUTCOMES:
        y = rows[emotion]
        edge = {1: 0.0, -1: 0.0}  # running ends of the positive and negative stacks
        for q in STACKED:
            v = d.loc[emotion, ("estimate", q)]
            s = 1 if v >= 0 else -1
            text = f"{v:+.1f}" if abs(v) >= UNSIGNED_ZERO_BELOW else "0.0"
            ax.barh(
                y,
                v,
                left=edge[s],
                height=height,
                color=CONTRIBUTION_COLOURS[q],
                edgecolor="white",
                lw=0.5,
                zorder=2,
            )
            centre = edge[s] + v / 2
            tag = " (n.s.)" if _not_significant(d, emotion, q) else ""
            if q == "residual":
                ax.annotate(
                    f"α = {text}{tag}",
                    xy=(centre, y + height / 2),
                    xytext=(centre, y + 0.5),
                    ha="center",
                    fontsize=5.5,
                    color="#444",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#999"),
                    zorder=6,
                )
            elif q == "nonquote_reactivity":
                ax.annotate(
                    f"non-quote = {text}{tag}",
                    xy=(centre, y + height / 2),
                    xytext=(centre, y + 0.5),
                    ha="center",
                    fontsize=5.5,
                    color="#8a5a10",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#999"),
                    zorder=6,
                )
            elif abs(v) >= INSIDE_LABEL_MIN_WIDTH:
                ax.text(
                    centre,
                    y,
                    f"{v:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white",
                    fontweight="bold",
                    zorder=6,
                )
            edge[s] += v
        gap = d.loc[emotion, ("estimate", "gap")]
        lo, hi = d.loc[emotion, ("ci_lo", "gap")], d.loc[emotion, ("ci_hi", "gap")]
        ax.errorbar(
            gap,
            y,
            xerr=[[gap - lo], [hi - gap]],
            fmt="D",
            color="#1A1A1A",
            ms=3.5,
            mec="white",
            mew=0.5,
            elinewidth=1.1,
            capsize=1.8,
            zorder=5,
        )
    ax.axvline(0, color="#666", ls="--", lw=0.8, alpha=0.6, zorder=1)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels([NAMES[e] for e in OUTCOMES], fontsize=7)
    ax.set_ylim(-0.78, 2.05)
    ax.set_xlabel("Cross-platform gap, X − Instagram (pp)")
    ax.xaxis.grid(True, ls="-", alpha=0.15, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)
    handles = [
        Line2D([0], [0], color=CONTRIBUTION_COLOURS[q], lw=4, label=QUANTITY_LABELS[q]) for q in STACKED
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="#1A1A1A",
            ms=4.5,
            markeredgecolor="white",
            label="Observed gap",
        )
    )
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5.5,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.02),
        handlelength=1.2,
        labelspacing=0.3,
        borderaxespad=0.0,
    )


def _panel_b(ax, d):
    """Each term and the total contribution with its own 95% interval, anger above happiness."""
    positions = np.arange(len(QUANTITY_ORDER), dtype=float)[::-1]
    offsets = {"anger": 0.16, "happiness": -0.16}
    for position, q in zip(positions, QUANTITY_ORDER):
        for emotion in OUTCOMES:
            c = EMOTION_COLOURS[emotion]
            v = d.loc[emotion, ("estimate", q)]
            lo, hi = d.loc[emotion, ("ci_lo", q)], d.loc[emotion, ("ci_hi", q)]
            y = position + offsets[emotion]
            ax.hlines(y, lo, hi, color=c, lw=1.4, zorder=3)
            for end in (lo, hi):
                ax.vlines(end, y - 0.08, y + 0.08, color=c, lw=0.9, zorder=3)
            ax.scatter([v], [y], color=c, s=22, marker="D", edgecolors="white", lw=0.5, zorder=5)
    ax.axvline(0, color="#666", ls="--", lw=0.8, alpha=0.6, zorder=1)
    ax.set_yticks(positions)
    ax.set_yticklabels([QUANTITY_LABELS[q] for q in QUANTITY_ORDER])
    ax.set_ylim(positions[-1] - 0.55, positions[0] + 1.15)
    ax.set_xlabel("Contribution to the gap (pp)")
    ax.xaxis.grid(True, ls="-", alpha=0.15, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)
    handles = [
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=EMOTION_COLOURS[emotion],
            ms=4.5,
            markeredgecolor="white",
            label=NAMES[emotion],
        )
        for emotion in OUTCOMES
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5.5,
        loc="upper left",
        bbox_to_anchor=(0.02, 1.02),
        labelspacing=0.3,
        borderaxespad=0.0,
    )


def fig5(table, path):
    """table: emotion, quantity, estimate, ci_lo, ci_hi (pp, as in Supplementary Table 2)."""
    d = _pivot(table)
    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(WIDTH, 82 * MM), gridspec_kw={"wspace": 0.55, "width_ratios": [1.12, 1]}
        )
        _panel_a(ax_a, d)
        _panel_b(ax_b, d)
        letter(ax_a, "a", -0.14, 1.12)
        letter(ax_b, "b", -0.34, 1.12)
        save(fig, path)
