"""Figure 5, Supplementary Table 2 and the Supplementary Note 4.4 table from the released moments
of the within-account gaps.

Every point estimate is refitted here from gap_moments.csv with model.summary; the 95%
intervals come from the 2,000 account bootstrap refits in bootstrap_intervals.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.common import MODEL
from matched_user.gap_decomposition.figures import fig5
from matched_user.gap_decomposition.model import summary


def gap_moments(data: Path):
    """Mean gaps (fractions) and the observed and disattenuated covariances (squared fractions),
    in MODEL order."""
    moments = pd.read_csv(data / "gap_moments.csv").set_index("measure").loc[list(MODEL)]

    def matrix(prefix):
        return moments[[prefix + name for name in MODEL]].to_numpy()

    observed = matrix("observed_cov_")
    # Disattenuated covariance: across-account covariance minus mean label-error covariance.
    return moments.mean_gap.to_numpy(), observed, observed - matrix("label_error_cov_")


def table_s2(data: Path, mean, covariance) -> pd.DataFrame:
    points = summary(mean, covariance)
    table = pd.read_csv(data / "bootstrap_intervals.csv")
    if set(zip(table.emotion, table.quantity)) != set(points):
        raise ValueError("bootstrap_intervals.csv must list every quantity of Supplementary Table 2")
    table.insert(2, "estimate", [points[key] for key in zip(table.emotion, table.quantity)])
    return table


def gap_variation(observed, covariance) -> pd.DataFrame:
    """Supplementary Note 4.4: the correlation of the anger and happiness gaps across accounts
    before disattenuation, and the disattenuated standard deviation of each emotion gap (pp).

    The three shares of emotional posts sum to one, so the other-emotion gap is minus the sum of
    the anger and happiness gaps and its variance is var(anger) + var(happiness) + 2 cov.
    """
    other = np.sqrt(covariance[0, 0] + covariance[1, 1] + 2 * covariance[0, 1])
    return pd.DataFrame(
        [
            dict(
                raw_gap_correlation=observed[0, 1] / np.sqrt(observed[0, 0] * observed[1, 1]),
                anger_sd_pp=100 * np.sqrt(covariance[0, 0]),
                happiness_sd_pp=100 * np.sqrt(covariance[1, 1]),
                other_emotion_sd_pp=100 * other,
            )
        ]
    )


def main(data: Path, output: Path) -> None:
    mean, observed, covariance = gap_moments(data)
    table = table_s2(data, mean, covariance)
    table.to_csv(output / "table_s2_gap_decomposition.csv", index=False)
    # The figure is drawn from the estimates at 4 decimals and the intervals at 3.
    fig5(table.round({"estimate": 4, "ci_lo": 3, "ci_hi": 3}), output / "fig5_gap_decomposition.pdf")
    gap_variation(observed, covariance).to_csv(output / "note4_4_gap_variation.csv", index=False)
