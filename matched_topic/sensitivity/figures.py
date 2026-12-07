"""Draw Supplementary Figures 1–3 (drawing only)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from matched_topic.common import FOCAL_CONTRASTS, PLATFORMS
from matched_topic.figure_style import COLOURS, MM, NAMES, PLATFORM_NAMES, STYLE, WIDTH, clean, letter, save

FOCAL_EMOTIONS = ("anger", "happiness")
FULL_SAMPLE_LINE = (0, (4, 2.5))  # dashes of the full-sample reference line
REFERENCE_PCT = (
    95  # dotted line in Figure S2a: 95% of subsets find the contrast, in its direction, at p < 0.05
)


def contrast_name(emotion, a, b):
    return f"{NAMES[emotion]}, {PLATFORM_NAMES[a]} − {PLATFORM_NAMES[b]}"


# The same helper is in matched_user/sensitivity/figures.py.
def _line(ax, x, rows, colour):
    """One sample-size curve: mean line with markers, the central-95% band and a dashed line
    at the full-sample value."""
    ax.fill_between(x, rows.lo, rows.hi, color=colour, alpha=0.2, lw=0, zorder=1)
    ax.axhline(rows.full_sample.iloc[0], color=colour, lw=0.8, ls=FULL_SAMPLE_LINE, zorder=2)
    ax.plot(x, rows["mean"], color=colour, lw=1.2, marker="o", ms=2.4, mec="white", mew=0.4, zorder=3)


# The same helper is in matched_user/sensitivity/figures.py.
def _handles(series, full_sample_label):
    """Legend handles for the curves, then the dashed full-sample line."""
    handles = [
        Line2D([], [], color=colour, lw=1.2, marker="o", ms=2.4, mec="white", mew=0.4, label=name)
        for name, colour in series
    ]
    return handles + [Line2D([], [], color="#666666", lw=0.8, ls=FULL_SAMPLE_LINE, label=full_sample_label)]


def _emotion_legend(what):
    return _handles([(NAMES[e], COLOURS[e]) for e in FOCAL_EMOTIONS], what)


def figS1(values, path):
    """One panel per platform: anger and happiness against posts per topic and platform."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(PLATFORMS), figsize=(WIDTH * len(PLATFORMS) / 3, 62 * MM), sharey=True
        )
        x = np.sort(values.posts_per_cell.unique())
        pad = 0.03 * (x.max() - x.min())
        top = np.ceil(values.hi.max() / 10) * 10
        for ax, platform, panel in zip(axes, PLATFORMS, "abc"):
            for emotion in FOCAL_EMOTIONS:
                rows = values[(values.emotion == emotion) & (values.platform == platform)]
                _line(ax, x, rows.sort_values("posts_per_cell"), COLOURS[emotion])
            ax.set_xlim(x.min() - pad, x.max() + pad)
            ax.set_xticks([100, 500, 1000, 1500, 2000])
            ax.set_xticklabels(["100", "500", "1,000", "1,500", "2,000"])
            ax.set_ylim(0, top)
            ax.set_xlabel("Posts per topic and platform")
            ax.set_title(PLATFORM_NAMES[platform], fontsize=8, pad=5)
            clean(ax)
            letter(ax, panel, x=-0.2 if panel == "a" else -0.08, y=1.1)
        axes[0].set_ylabel("Share of emotional posts (%)")
        fig.legend(
            handles=_emotion_legend("All posts"),
            loc="lower center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.97),
            handlelength=2.2,
            columnspacing=1.6,
        )
        fig.subplots_adjust(wspace=0.12)
        save(fig, path)


def figS2(profiles, contrasts, path):
    """a, for each focal contrast, the share of random topic subsets whose mean difference is in the
    predicted direction and whose paired t-test across the subset's topics gives p < 0.05, against
    the number of topics (from three topics); b–d, the platform shares averaged over random topic
    subsets of each size (drawn independently of those in a)."""
    # X–Instagram contrasts are solid with circles, Bluesky–Instagram contrasts dashed with squares.
    style = {"x": ("-", "o"), "bluesky": ((0, (4, 2)), "s")}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 120 * MM))
        grid = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], hspace=0.95, wspace=0.12)
        ax = fig.add_subplot(grid[0, :])
        ax.axhline(REFERENCE_PCT, color="#999999", lw=0.7, ls=":", zorder=1)
        handles = []
        for emotion, a, b in FOCAL_CONTRASTS:
            rows = contrasts[
                (contrasts.emotion == emotion) & (contrasts.platform_a == a) & (contrasts.platform_b == b)
            ]
            rows = rows.dropna(subset=["significant_in_direction"]).sort_values("topics")
            ls, marker = style[a if b == "instagram" else b]
            handles += ax.plot(
                rows.topics,
                100 * rows.significant_in_direction,
                color=COLOURS[emotion],
                lw=1.2,
                ls=ls,
                marker=marker,
                ms=2.6,
                mec="white",
                mew=0.4,
                zorder=3,
                label=contrast_name(emotion, a, b),
            )
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(0, 103)
        ax.set_xlabel("Number of topics")
        ax.set_ylabel("Subsets with p < 0.05 (%)")
        clean(ax)
        letter(ax, "a", x=-0.075, y=1.1)
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=2,
            frameon=False,
            handlelength=2.6,
            columnspacing=1.8,
        )
        x = np.sort(profiles.topics.unique())
        pad = 0.03 * (x.max() - x.min())
        top = np.ceil(profiles.hi.max() / 10) * 10
        axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
        for i, (axp, platform, panel) in enumerate(zip(axes, PLATFORMS, "bcd")):
            for emotion in FOCAL_EMOTIONS:
                rows = profiles[(profiles.emotion == emotion) & (profiles.platform == platform)]
                _line(axp, x, rows.sort_values("topics"), COLOURS[emotion])
            axp.set_xlim(x.min() - pad, x.max() + pad)
            axp.set_xticks([1, 5, 10, 15, 20])
            axp.set_ylim(0, top)
            axp.set_xlabel("Number of topics")
            axp.set_title(PLATFORM_NAMES[platform], fontsize=8, pad=5)
            if i:
                axp.tick_params(labelleft=False)
            clean(axp)
            letter(axp, panel, x=-0.34 if panel == "b" else -0.08, y=1.1)
        axes[0].set_ylabel("Share of emotional posts (%)")
        y1 = axes[0].get_position().y1
        fig.legend(
            handles=_emotion_legend("All 20 topics"),
            loc="lower center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, y1 + 0.045),
            handlelength=2.2,
            columnspacing=1.6,
        )
        save(fig, path)


def figS3(left_out, path):
    """Each focal contrast with one topic left out, with its 95% interval across the other 19;
    the band and line are the all-topic estimate and interval."""
    topics = sorted(left_out.left_out.unique())
    y = np.arange(len(topics))[::-1]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 98 * MM), sharey=True)
        for ax, (emotion, a, b), panel in zip(axes, FOCAL_CONTRASTS, "abcd"):
            rows = left_out[
                (left_out.emotion == emotion) & (left_out.platform_a == a) & (left_out.platform_b == b)
            ]
            r = rows.set_index("left_out").loc[topics]
            colour = COLOURS[emotion]
            ax.axvspan(
                r.full_sample_ci_lo.iloc[0],
                r.full_sample_ci_hi.iloc[0],
                color=colour,
                alpha=0.13,
                lw=0,
                zorder=0,
            )
            ax.axvline(r.full_sample.iloc[0], color=colour, lw=0.9, zorder=1)
            ax.hlines(y, r.ci_lo, r.ci_hi, color=colour, lw=0.9, zorder=2)
            ax.plot(r.estimate, y, "o", color=colour, ms=3, mec="white", mew=0.4, zorder=3)
            ax.set_title(f"{NAMES[emotion]}\n{PLATFORM_NAMES[a]} − {PLATFORM_NAMES[b]}", fontsize=8, pad=5)
            ax.set_xlabel("Difference (pp)")
            ax.set_ylim(-0.7, len(topics) - 0.3)
            ax.tick_params(axis="y", length=0)
            clean(ax)
            letter(ax, panel, x=-0.12 if panel != "a" else -0.9, y=1.1)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels([f"without {t}" for t in topics], fontsize=6.5)
        handles = [
            Line2D(
                [],
                [],
                color="#555555",
                lw=0.9,
                marker="o",
                ms=3,
                mec="white",
                mew=0.4,
                label="One topic left out (95% CI across the other 19)",
            ),
            plt.Rectangle((0, 0), 1, 1, color="#555555", alpha=0.2, lw=0, label="All 20 topics (95% CI)"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.55, 0.965),
            columnspacing=1.6,
        )
        fig.subplots_adjust(wspace=0.18)
        save(fig, path)
