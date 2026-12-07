"""The regression behind Figure 5 and Supplementary Table 2 (Methods 3.5; Supplementary Note 7.2).

Each account's X-minus-Instagram gap in anger and in happiness is regressed on its gaps in
non-quote reactivity and self-presentation and on its quote-tweet share on X (Instagram has
no quote-tweets, so that share is also its gap). The slopes are solved from second moments
across accounts after subtracting the average label-sampling error covariance, and the
intercept is fixed so that the fit passes through the means. A behaviour's contribution is
its slope times its mean gap; the residual is the gap expected with no behavioural gap.
Rates are fractions inside this module and percentage points in its outputs.
"""

import numpy as np

from matched_user.common import BEHAVIOURS, OUTCOMES


def moments(gaps, noise):
    """Mean gaps and their covariance across accounts, minus the mean error covariance.

    gaps: (accounts, 5) X-minus-Instagram differences in MODEL order.
    noise: (accounts, 5, 5) label-sampling error covariance of each account's differences.
    """
    mean = gaps.mean(axis=0)
    centred = gaps - mean
    covariance = centred.T @ centred / len(gaps) - noise.mean(axis=0)
    return mean, covariance


def fit(mean, covariance):
    """Slopes (3 behaviours x 2 emotions), contributions in pp and residuals in pp."""
    slopes = np.linalg.solve(covariance[2:, 2:], covariance[2:, :2])
    contributions = 100 * slopes * mean[2:, None]
    residual = 100 * mean[:2] - contributions.sum(axis=0)
    return slopes, contributions, residual


def summary(mean, covariance):
    """Every quantity of Supplementary Table 2, keyed by (emotion, quantity).

    Quantities shared by both emotions (the mean shift in each behaviour, their correlations and
    variance inflation factors, and the correlation of the two emotion gaps) use the key
    ("both", ...).
    """
    slopes, contributions, residual = fit(mean, covariance)
    total = contributions.sum(axis=0)
    rows = {}
    for j, emotion in enumerate(OUTCOMES):
        for k, behaviour in enumerate(BEHAVIOURS):
            rows[emotion, behaviour] = contributions[k, j]
            rows[emotion, f"slope_{behaviour}"] = slopes[k, j]
        rows[emotion, "residual"] = residual[j]
        rows[emotion, "gap"] = 100 * mean[j]
        rows[emotion, "total_contribution"] = total[j]
        # The total contribution is in pp and the gap mean[j] a fraction, so the ratio is already
        # a percentage of the gap.
        rows[emotion, "percent_explained"] = total[j] / mean[j]
        rows[emotion, "r_squared_pct"] = 100 * slopes[:, j] @ covariance[2:, j] / covariance[j, j]
    sd = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(sd, sd)
    rows["both", "gap_correlation"] = correlation[0, 1]
    vif = np.diag(np.linalg.inv(correlation[2:, 2:]))
    for k, behaviour in enumerate(BEHAVIOURS):
        rows["both", f"mean_shift_{behaviour}"] = 100 * mean[2 + k]
        rows["both", f"vif_{behaviour}"] = vif[k]
        for earlier in range(k):
            rows["both", f"r_{behaviour}_{BEHAVIOURS[earlier]}"] = correlation[2 + k, 2 + earlier]
    return rows
