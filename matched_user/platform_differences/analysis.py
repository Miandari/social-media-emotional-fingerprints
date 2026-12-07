"""Figure 2: the same accounts' emotional profiles on X and Instagram."""

from pathlib import Path

import pandas as pd

from matched_user.platform_differences import figures


def draw(data, output=None, points=None):
    """Draw Figure 2 from data/. from_labels.py passes the account points (and no output) to
    render the point layers into data/scatter_layers instead."""
    estimates = pd.read_csv(data / "platform_estimates.csv")
    path = None if output is None else output / "fig2_platform_differences.pdf"
    figures.figure2(estimates, data / "scatter_layers", path, points)


def main(data: Path, output: Path) -> None:
    draw(data, output)
