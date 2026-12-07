"""Build platform_differences/data/ from the de-identified labels.

Every estimate is a mean over accounts that have the share on both platforms, each account
weighted equally, with the 2,000 account bootstrap resamples for intervals and p-values
(Methods 3.1 and 3.3, Supplementary Note 7.4). Also renders the account point layers of
Figure 2b–c.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from matched_user.common import OUTCOMES, SCOPES, bootstrap_summary, scopes
from matched_user.label_correction.estimator import PLATFORM_MEASURES, account_estimates
from matched_user.platform_differences import analysis

# Measures whose X − Instagram difference gets a sign test, and the platform expected to be higher.
SIGN_TESTS = [
    ("anger", "x"),
    ("happiness", "instagram"),
    ("reactivity", "x"),
    ("nonquote_reactivity", "instagram"),
    ("self_presentation", "instagram"),
]


def paired_means(pair, resamples):
    """Mean share on each platform over the accounts that have both, in the full cohort and
    in each bootstrap resample."""
    pair = np.where(np.isfinite(pair).all(axis=1)[:, None], pair, np.nan)
    means = np.nanmean(pair, axis=0)
    draws = np.nanmean(pair[resamples], axis=1)
    return means, draws


def odds_ratio(p):
    """X-versus-Instagram odds ratio of two platform means (Supplementary Note 7.4)."""
    return (p[..., 0] / (1 - p[..., 0])) / (p[..., 1] / (1 - p[..., 1]))


def platform_estimates(estimates):
    """Mean share on X and on Instagram and the mean X − Instagram difference of every measure
    (Methods 3.3, Supplementary Note 7.3), with bootstrap intervals and p-values (Methods 3.1,
    Supplementary Note 7.4); and the odds ratios of anger and happiness."""
    rows, odds = [], []
    for measure in PLATFORM_MEASURES:
        pair = estimates.share(measure)
        mean, draws = paired_means(pair, estimates.resamples)
        accounts = np.isfinite(pair).all(axis=1).sum()
        for scope, point, boot in zip(SCOPES, scopes(mean), scopes(draws)):
            rows.append(
                dict(
                    measure=measure,
                    scope=scope,
                    accounts=accounts,
                    **bootstrap_summary(100 * point, 100 * boot),
                )
            )
        if measure in OUTCOMES:
            lo, hi = np.percentile(odds_ratio(draws), [2.5, 97.5])
            odds.append(dict(emotion=measure, odds_ratio=odds_ratio(mean), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(odds)


def sign_tests(estimates):
    """Share of accounts whose X − Instagram difference has the expected sign (ties count
    one half), its bootstrap interval, and a two-sided sign test against 50%."""
    rows = []
    for measure, higher_on in SIGN_TESTS:
        sign = 1 if higher_on == "x" else -1
        difference = sign * scopes(estimates.share(measure))[-1]
        positive, negative = (difference > 0).sum(), (difference < 0).sum()
        side = np.where(np.isfinite(difference), (difference > 0) + 0.5 * (difference == 0), np.nan)
        lo, hi = np.percentile(100 * np.nanmean(side[estimates.resamples], axis=1), [2.5, 97.5])
        rows.append(
            dict(
                measure=measure,
                higher_on=higher_on,
                positive=positive,
                negative=negative,
                share_pct=100 * np.nanmean(side),
                ci_lo=lo,
                ci_hi=hi,
                p=stats.binomtest(positive, positive + negative).pvalue,
            )
        )
    return pd.DataFrame(rows)


def account_points(estimates):
    """Each account's anger and happiness shares on X and Instagram, in percent (Figure 2b–c)."""
    points = {}
    for emotion in OUTCOMES:
        x, y = estimates.share(emotion).T
        keep = np.isfinite(x) & np.isfinite(y)
        points[emotion] = (100 * x[keep], 100 * y[keep])
    return points


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    means, odds = platform_estimates(estimates)
    means.to_csv(data / "platform_estimates.csv", index=False)
    odds.to_csv(data / "odds_ratios.csv", index=False)
    sign_tests(estimates).to_csv(data / "sign_tests.csv", index=False)
    analysis.draw(data, points=account_points(estimates))
