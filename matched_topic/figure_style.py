"""Figure style shared by the matched-topic figures (Figure 1 and Supplementary Figures 1–3)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
WIDTH = 180 * MM  # full page width, inches

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "figure.facecolor": "white",
    "figure.edgecolor": "white",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.grid": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 6,
    "text.color": "#1A1A1A",
    "axes.labelcolor": "#1A1A1A",
}

COLOURS = {"anger": "#C44E52", "happiness": "#E5A84B", "other_emotion": "#7F8F4E"}
NAMES = {"anger": "Anger", "happiness": "Happiness", "other_emotion": "Other emotions"}
PLATFORM_NAMES = {"x": "X", "bluesky": "Bluesky", "instagram": "Instagram"}
HATCHES = {"x": None, "bluesky": "....", "instagram": "////"}


def save(fig, path):
    """Write a PDF without a creation date, so identical inputs give identical files."""
    fig.savefig(
        Path(path).with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
        edgecolor="none",
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def letter(ax, text, x=-0.16, y=1.08):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
