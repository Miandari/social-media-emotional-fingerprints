"""Figure style shared by the matched-user figures (Figures 2–5 and Supplementary Figures 4–7)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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

COLOURS = {
    "anger": "#C44E52",
    "happiness": "#E5A84B",
    "other_emotion": "#7F8F4E",
    "political": "#D55E00",
    "nonpolitical": "#0072B2",
    "line": "#505050",
    "x": "#2C2C2C",
    "instagram": "#C13584",
    "x_minus_instagram": "#5B8FA3",
    "no_quote_tweets": "#009E73",
    "anger_points": "#A65353",
    "happiness_points": "#D4A84B",
    "more_on_instagram": "#C13584",
    "more_on_x": "#4A4A4A",
}
NAMES = {"anger": "Anger", "happiness": "Happiness", "other_emotion": "Other emotions"}
PLATFORM_NAMES = {"x": "X", "instagram": "Instagram"}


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


def account_layer(ax, path, points=None, *, colour, size, alpha, linewidth):
    """Draw one marker per account from a transparent image layer.

    The released data hold each panel's account markers as a PNG rather than as numbers,
    because account-level estimates are not public. With `points` (x and y arrays, from the
    de-identified labels), this renders the layer at the axes' exact size and saves it to
    `path` first. Either way the saved layer is then placed on the axes.
    """
    path = Path(path)
    if points is not None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from PIL import Image

        x, y = points
        path.parent.mkdir(parents=True, exist_ok=True)
        ax.apply_aspect()
        width, height = ax.get_window_extent().size
        dpi = ax.figure.dpi
        layer = Figure(figsize=(round(width) / dpi, round(height) / dpi), dpi=dpi, frameon=False)
        canvas = FigureCanvasAgg(layer)
        markers = layer.add_axes([0, 0, 1, 1])
        markers.set_axis_off()
        markers.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())
        markers.scatter(x, y, color=colour, s=size, alpha=alpha, edgecolors="white", lw=linewidth)
        canvas.draw()
        Image.fromarray(np.asarray(canvas.buffer_rgba())).save(path)
    ax.imshow(
        plt.imread(path),
        extent=(*ax.get_xlim(), *ax.get_ylim()),
        aspect=ax.get_aspect(),
        interpolation="none",
        origin="upper",
        zorder=3,
    )
