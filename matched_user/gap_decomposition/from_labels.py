"""Build gap_decomposition/data/ from the de-identified labels.

Figure 5 and Supplementary Table 2 need only the means and covariances of the five
within-account gaps (gap_moments.csv) and the percentile intervals of the 2,000 account
bootstrap refits (bootstrap_intervals.csv). The permutation and split-half checks of
Supplementary Notes 4.1-4.2 and the divergence bands of Supplementary Table 3 need each
account's gaps, so they are computed here and released as final tables. The Note 4.4 table
follows from gap_moments.csv alone, so analysis.py computes it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from matched_user.common import MODEL, OUTCOMES
from matched_user.gap_decomposition.model import fit, moments, summary
from matched_user.label_correction.estimator import account_estimates, load_resampling_draws

# Supplementary Table 3 groups accounts by behavioural divergence at these cut points (pp).
DIVERGENCE_EDGES = [20, 40, 60, 80]
DIVERGENCE_BANDS = ["under_20", "20_to_40", "40_to_60", "60_to_80", "over_80"]


def gap_moments(gaps, noise):
    """Mean gaps, their covariance across accounts and the mean label-error covariance (fractions)."""
    observed = np.cov(gaps, rowvar=False, ddof=0)
    label_error = noise.mean(axis=0)
    table = pd.DataFrame({"measure": MODEL, "mean_gap": gaps.mean(axis=0)})
    for j, name in enumerate(MODEL):
        table["observed_cov_" + name] = observed[:, j]
        table["label_error_cov_" + name] = label_error[:, j]
    return table


def bootstrap_intervals(gaps, noise, resamples):
    """2.5th and 97.5th percentiles of every Supplementary Table 2 quantity over the refits."""
    refits = [summary(*moments(gaps[i], noise[i])) for i in resamples]
    keys = list(refits[0])
    values = np.array([[refit[key] for key in keys] for refit in refits])
    if not np.isfinite(values).all():
        # For example, a resample whose disattenuated variance turns negative has no correlation
        # or VIF; its percentiles would be undefined, so stop rather than write a silent NaN.
        raise ValueError("a bootstrap refit of Supplementary Table 2 is not finite")
    lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
    emotion, quantity = zip(*keys)
    return pd.DataFrame(dict(emotion=emotion, quantity=quantity, ci_lo=lo, ci_hi=hi))


def permutation_p(null, observed):
    """Two-sided permutation p-value, (k + 1)/(B + 1), where k counts the B permutations at least
    as far from zero as the observed value: the convention of bootstrap_p in matched_user/common.py
    (Supplementary Note 7.4)."""
    k = np.sum(abs(null) >= abs(observed))
    return (k + 1) / (len(null) + 1)


def checks(gaps, noise, draws):
    """Supplementary Notes 4.1 (permutation) and 4.2 (split-half estimation).

    Each permutation pairs every account's emotion gaps with a donor account's behaviour gaps
    by replacing the emotion-behaviour cross-moments; the means and the other moments are kept.
    Each split estimates the slopes on half the accounts and evaluates the residual, the mean
    emotion gap minus the fitted behavioural part, on the other half.
    """
    mean, covariance = moments(gaps, noise)
    _, contributions, residual = fit(mean, covariance)
    centred = gaps - mean
    null = []
    for donors in draws["permutations"]:
        trial = covariance.copy()
        cross = centred[donors, 2:].T @ centred[:, :2] / len(gaps)
        trial[2:, :2], trial[:2, 2:] = cross, cross.T
        _, shuffled, shuffled_residual = fit(mean, trial)
        null.append([shuffled.sum(axis=0), shuffled_residual])
    null = np.array(null)
    permutation, split_half = [], []
    for j, emotion in enumerate(OUTCOMES):
        observed = contributions[:, j].sum()
        null_contribution, null_residual = null[:, 0, j], null[:, 1, j]
        permutation.append(
            dict(
                check="permutation",
                emotion=emotion,
                accounts=len(gaps),
                draws=len(null_contribution),
                total_contribution=observed,
                residual=residual[j],
                null_total_contribution_mean=null_contribution.mean(),
                null_total_contribution_sd=null_contribution.std(ddof=1),
                p_total_contribution=permutation_p(null_contribution, observed),
                p_residual=permutation_p(null_residual, residual[j]),
            )
        )
        held_out = []
        for train in draws["split_halves"][j]:
            test = np.ones(len(gaps), bool)
            test[train] = False
            slopes, _, _ = fit(*moments(gaps[train], noise[train]))
            held_out.append(100 * (gaps[test, j].mean() - gaps[test, 2:].mean(0) @ slopes[:, j]))
        median, lo, hi = np.percentile(held_out, [50, 2.5, 97.5])
        split_half.append(
            dict(
                check="split_half",
                emotion=emotion,
                accounts=len(gaps),
                draws=len(held_out),
                residual=residual[j],
                heldout_residual_median=median,
                heldout_residual_lo=lo,
                heldout_residual_hi=hi,
            )
        )
    return pd.DataFrame(permutation + split_half)


def divergence(gaps, resamples):
    """Supplementary Table 3: the mean emotion gap by band of behavioural divergence,
    |Δ non-quote reactivity| + |Δ self-presentation| + quote-tweet share on X (pp), and the
    Spearman correlation of divergence with each gap."""
    distance = 100 * (abs(gaps[:, 2]) + abs(gaps[:, 3]) + gaps[:, 4])
    band = np.digitize(distance, DIVERGENCE_EDGES)
    rows = []
    for j, emotion in enumerate(OUTCOMES):
        y = 100 * gaps[:, j]
        for b, name in enumerate([*DIVERGENCE_BANDS, "all"]):
            group = np.ones(len(y), bool) if name == "all" else band == b
            draws = np.nanmean(np.where(group, y, np.nan)[resamples], axis=1)
            rows.append(
                (emotion, "gap", name, group.sum(), y[group].mean(), *np.percentile(draws, [2.5, 97.5]))
            )
        rho = stats.spearmanr(distance, y).statistic
        draws = [stats.spearmanr(distance[i], y[i]).statistic for i in resamples]
        rows.append((emotion, "spearman_rho", "all", len(y), rho, *np.percentile(draws, [2.5, 97.5])))
    columns = ["emotion", "quantity", "divergence_band", "accounts", "estimate", "ci_lo", "ci_hi"]
    return pd.DataFrame(rows, columns=columns)


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    gaps, noise = estimates.model_gaps()
    draws = load_resampling_draws(labels, estimates.accounts)
    gap_moments(gaps, noise).to_csv(data / "gap_moments.csv", index=False)
    bootstrap_intervals(gaps, noise, estimates.resamples).to_csv(
        data / "bootstrap_intervals.csv", index=False
    )
    checks(gaps, noise, draws).to_csv(data / "note4_checks.csv", index=False, float_format="%.6g")
    divergence(gaps, estimates.resamples).to_csv(data / "table_s3_divergence.csv", index=False)
