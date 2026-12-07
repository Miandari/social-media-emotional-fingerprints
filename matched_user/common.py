"""Small helpers shared by the matched-user analyses."""

import numpy as np

PLATFORMS = ("x", "instagram")
SCOPES = ("x", "instagram", "x_minus_instagram")

# Figure 5 regresses the two emotion gaps on the three behaviour gaps, in this order.
OUTCOMES = ("anger", "happiness")
BEHAVIOURS = ("nonquote_reactivity", "self_presentation", "quote_tweeting")
MODEL = OUTCOMES + BEHAVIOURS


def scopes(pair):
    """X, Instagram and X minus Instagram from an array whose last axis is (X, Instagram)."""
    return [pair[..., 0], pair[..., 1], pair[..., 0] - pair[..., 1]]


def bootstrap_p(draws):
    """Two-sided bootstrap p-value, 2(k + 1)/(B + 1), where k counts the draws on the
    less common side of zero (Supplementary Note 7.4)."""
    draws = np.asarray(draws)
    k = min(np.sum(draws <= 0), np.sum(draws >= 0))
    return min(1, 2 * (k + 1) / (len(draws) + 1))


def bootstrap_summary(point, draws):
    """Point estimate, percentile 95% interval and bootstrap p-value."""
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(estimate=point, ci_lo=lo, ci_hi=hi, p_boot=bootstrap_p(draws))


def holm(p):
    """Holm step-down adjusted p-values, returned in the original order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted
