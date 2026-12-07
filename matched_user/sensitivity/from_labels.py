"""Build sensitivity/data/ (Supplementary Figures 4–7, Supplementary Note 4.3) from the labels.

Posts: each account is cut to its first k posts on each platform in each of the 100 saved
random orders (post_ranks.npy), separately within its judge-labelled and unlabelled posts so
that the cut keeps the account's labelled fraction; a smaller cut is always a subset of a
larger one within the same order. Each cut is corrected against the judge labels inside it,
with the same estimator as the full analysis. Accounts: 1,000 saved random subsets per size
(resampling_draws.npz) re-estimate the profiles and refit the decomposition.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from matched_user.common import BEHAVIOURS, MODEL, OUTCOMES, PLATFORMS
from matched_user.gap_decomposition.model import fit, moments
from matched_user.label_correction.estimator import account_estimates, correct, load_resampling_draws, prepare

POST_CAPS = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200])
ACCOUNT_SIZES = [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550]
POST_ORDERS = 100  # saved random orders of each account's posts
# A cut keeps at least two judge-labelled posts, so that the label-error variance of the cut
# (divisor: labelled posts - 1) is defined.
MIN_LABELLED_PER_CUT = 2
# The full_sample reference values are the Figure 5 terms at six significant digits.
FULL_SAMPLE_DIGITS = 6

# Supplementary Figures 4 and 5: the platform shares of anger and happiness (%).
SHARE_KEYS = [(emotion, platform) for emotion in OUTCOMES for platform in PLATFORMS]
# Supplementary Figures 6 and 7: the decomposition terms (pp), in the order summarize() returns.
TERM_KEYS = [(emotion, term) for emotion in OUTCOMES for term in (*BEHAVIOURS, "residual", "gap")]
# Decomposition terms of the post-sampling noise model (Supplementary Note 4.3), in row order.
NOISE_TERMS = [
    "gap",
    "total_contribution",
    "nonquote_reactivity",
    "quote_tweeting",
    "self_presentation",
    "residual",
]
# Pairs of gaps whose post-sampling noise correlation is reported (quantity r_<first>_<second>).
NOISE_CORRELATIONS = [
    ("self_presentation", "anger"),
    ("self_presentation", "happiness"),
    ("quote_tweeting", "self_presentation"),
]
NOISE_CHECK_POSTS = 20  # posts per account and platform at which reliability is also reported


def summarize(values, noise):
    """Mean shares (%) on accounts with both platforms, and the decomposition terms (pp)."""
    shares = []
    for j in range(len(OUTCOMES)):
        pair = values[:, :, j]
        shares.extend(100 * pair[np.isfinite(pair).all(1)].mean(0))
    gap = values[:, 0] - values[:, 1]
    use = np.isfinite(gap).all(1)
    mean, covariance = moments(gap[use], noise[use])
    _, contributions, residual = fit(mean, covariance)
    return shares, np.vstack([contributions, residual, 100 * mean[: len(OUTCOMES)]]).T.ravel()


def full_sample(terms):
    """The full-sample reference values, at FULL_SAMPLE_DIGITS significant digits."""
    return [float(f"{v:.{FULL_SAMPLE_DIGITS}g}") for v in terms]


def curve(draws, keys, columns, size_column, size, full):
    """Mean, central 95% and s.d. across repetitions of each series at one size."""
    mean = np.mean(draws, axis=0)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    sd = np.std(draws, axis=0)
    return [
        {
            size_column: size,
            **dict(zip(columns, key)),
            "mean": mean[j],
            "lo": lo[j],
            "hi": hi[j],
            "sd": sd[j],
            "full_sample": full[j],
            "reps": len(draws),
        }
        for j, key in enumerate(keys)
    ]


def sample_posts(terms, full_values, full_noise, ranks):
    """Shares and decomposition at every post cap, and the per-cell post-sampling noise.

    All five Figure 5 shares have the same denominator, the cell's emotional posts. Prefix sums
    over each order give the cut's classifier sums and judge-minus-classifier sums at every
    cap, and prefix sums of their cross-products give the full 5 x 5 label-error covariance.
    """
    n_cells = max(terms.cell) + 1
    repeats = len(ranks)
    k = len(MODEL)
    values = np.empty((repeats, len(POST_CAPS), n_cells, k))
    noise = np.zeros((repeats, len(POST_CAPS), n_cells // len(PLATFORMS), k, k))
    sampling_noise = np.empty((n_cells, k, k))
    sizes = np.bincount(terms.cell)
    groups = np.split(np.argsort(terms.cell, kind="stable"), sizes.cumsum()[:-1])
    labelled_index = np.cumsum(terms.labelled) - 1
    classifier = np.column_stack([terms.numerator, terms.denominator[:, 0]])
    for c, group in enumerate(groups):
        lab = group[terms.labelled[group]]
        other = group[~terms.labelled[group]]
        n, m = len(group), len(lab)
        take = np.minimum(n, POST_CAPS)
        take_lab = np.where(take == n, m, np.clip(np.rint(take * m / n), MIN_LABELLED_PER_CUT, m)).astype(int)
        chosen = np.argsort(ranks[:, lab], axis=1)
        rest = np.argsort(ranks[:, other], axis=1)

        def prefix(rows, order, count):
            """Sum the first count[i] shuffled rows at each cap i."""
            sums = rows[order].cumsum(axis=1)
            return np.concatenate([np.zeros((repeats, 1, *rows.shape[1:])), sums], axis=1)[:, count]

        total = prefix(classifier[lab], chosen, take_lab) + prefix(classifier[other], rest, take - take_lab)
        dn, dd = terms.delta_num[labelled_index[lab]], terms.delta_den[labelled_index[lab], :1]
        delta = np.column_stack([dn, dd])
        summed = prefix(delta, chosen, take_lab)
        # Flatten repetition and cap while applying the same ratio estimator as Figure 5.
        sn = total[:, :, :k].reshape(-1, k)
        sd = total[:, :, k:].reshape(-1, 1)
        ratio, den = correct(
            sn,
            sd,
            summed[:, :, :k].reshape(-1, k),
            summed[:, :, k:].reshape(-1, 1),
            np.tile(take, repeats),
            np.tile(take_lab, repeats),
        )
        ratio = ratio.reshape(repeats, -1, k)
        den = den.reshape(repeats, -1, 1, 1)
        # Cov(dN - ratio*dD) from the joint covariance of dN and dD.
        product = delta[:, :, None] * delta[:, None, :]
        cross = (
            prefix(product, chosen, take_lab)
            - summed[:, :, :, None] * summed[:, :, None, :] / take_lab[None, :, None, None]
        )
        residual_cov = (
            cross[:, :, :k, :k]
            - ratio[:, :, :, None] * cross[:, :, k:, :k]
            - cross[:, :, :k, k:] * ratio[:, :, None, :]
            + ratio[:, :, :, None] * ratio[:, :, None, :] * cross[:, :, k:, k:]
        )
        multiplier = take**2 * (1 / take_lab - 1 / take) / (take_lab - 1)
        noise[:, :, c // len(PLATFORMS)] += multiplier[None, :, None, None] * residual_cov / den**2
        values[:, :, c] = np.where(total[:, :, k:] >= 1, ratio, np.nan)
        # Post-sampling variance of the cell's five shares for one post, from its judge labels.
        judge_n = terms.numerator[lab] + dn
        judge_d = terms.denominator[lab, 0] + dd[:, 0]
        if judge_d.sum():
            rate = judge_n.sum(0) / judge_d.sum()
            sampling_noise[c] = np.cov((judge_n - judge_d[:, None] * rate).T) / judge_d.mean() ** 2
        else:
            # With no emotional post in the cell's judge sample, the per-post variance of its
            # shares cannot be estimated from that sample, so the cell adds no post-sampling
            # noise (see the README for how many cells this affects).
            sampling_noise[c] = 0

    values = values.reshape(repeats, len(POST_CAPS), -1, len(PLATFORMS), k)
    # At 200 posts every cut holds all of an account's posts, so it must equal the full analysis.
    np.testing.assert_allclose(values[0, -1], full_values, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(noise[0, -1], full_noise, atol=1e-10)
    full_shares, full_terms = summarize(full_values, full_noise)
    full_terms = full_sample(full_terms)
    share_rows, term_rows = [], []
    for j, cap in enumerate(POST_CAPS):
        shares, decompositions = zip(*(summarize(values[r, j], noise[r, j]) for r in range(repeats)))
        share_rows.extend(
            curve(shares, SHARE_KEYS, ["emotion", "platform"], "posts_per_account", cap, full_shares)
        )
        term_rows.extend(
            curve(decompositions, TERM_KEYS, ["emotion", "quantity"], "posts_per_account", cap, full_terms)
        )
    return pd.DataFrame(share_rows), pd.DataFrame(term_rows), sampling_noise, sizes


def post_sampling_noise(values, noise, sampling_noise, sizes):
    """Supplementary Note 4.3: the decomposition predicted when the post-sampling noise of a cut
    is added to the disattenuated moments, and with the noise of the full posts removed; the
    reliability of each regressor; and the correlation of the noise between gaps at 20 posts."""
    mean, covariance = moments(values[:, 0] - values[:, 1], noise)
    rows = []

    def add(kind, posts, second_moments):
        _, contributions, residual = fit(mean, second_moments)
        for j, emotion in enumerate(OUTCOMES):
            terms = {
                "gap": 100 * mean[j],
                "total_contribution": contributions[:, j].sum(),
                "residual": residual[j],
                **{behaviour: contributions[k, j] for k, behaviour in enumerate(BEHAVIOURS)},
            }
            for term in NOISE_TERMS:
                rows.append((kind, posts, emotion, term, terms[term]))

    def account_noise(scale):
        """Mean over accounts of the post-sampling covariance of the five gaps."""
        k = len(MODEL)
        cells = (sampling_noise * scale[:, None, None]).reshape(-1, len(PLATFORMS), k, k)
        return cells.sum(axis=1).mean(axis=0)

    full_posts = account_noise(1 / sizes)
    add("full_sample", POST_CAPS[-1], covariance)
    for k in POST_CAPS:
        extra = account_noise(1 / np.minimum(k, sizes) - 1 / sizes)
        add("predicted_from_post_sampling_noise", k, covariance + extra)
    add("full_size_sampling_noise_removed", POST_CAPS[-1], covariance - full_posts)
    extra = account_noise(1 / np.minimum(NOISE_CHECK_POSTS, sizes) - 1 / sizes)
    # Reliability (Note 4.3): the variance of the accounts' underlying tendencies over that variance
    # plus the post-sampling noise of the values. The underlying variance is the disattenuated
    # variance minus the noise of the full posts; at 20 posts the noise of the cut is added.
    for regressor in BEHAVIOURS:
        j = MODEL.index(regressor)
        variance = covariance[j, j]
        underlying = variance - full_posts[j, j]
        rows.extend(
            [
                ("regressor", POST_CAPS[-1], "both", f"between_account_variance_{regressor}", 1e4 * variance),
                (
                    "regressor",
                    NOISE_CHECK_POSTS,
                    "both",
                    f"reliability_{regressor}",
                    underlying / (variance + extra[j, j]),
                ),
                (
                    "regressor",
                    POST_CAPS[-1],
                    "both",
                    f"reliability_{regressor}",
                    underlying / variance,
                ),
            ]
        )
    for first, second in NOISE_CORRELATIONS:
        left, right = MODEL.index(first), MODEL.index(second)
        correlation = extra[left, right] / np.sqrt(extra[left, left] * extra[right, right])
        rows.append(("noise_correlation", NOISE_CHECK_POSTS, "both", f"r_{first}_{second}", correlation))
    return pd.DataFrame(rows, columns=["kind", "posts_per_account", "emotion", "quantity", "value"])


def sample_accounts(values, noise, draws):
    """Shares, decomposition and the two gaps in random subsets of accounts."""
    full_shares, full_terms = summarize(values, noise)
    full_terms = full_sample(full_terms)
    share_rows, term_rows, gap_rows = [], [], []
    emotions = len(OUTCOMES)
    full_gaps = values[:, 0, :emotions] - values[:, 1, :emotions]
    full_direction = np.sign(full_gaps.mean(axis=0))
    n = len(values)
    too_large = [size for size in ACCOUNT_SIZES if size >= n]
    if too_large:
        raise ValueError(
            f"ACCOUNT_SIZES must all be smaller than the {n} accounts (the full cohort is added as the "
            f"last size); got {too_large}"
        )
    # The last size is the full cohort, a single 'subset' of every account (reps = 1).
    for size in [*ACCOUNT_SIZES, n]:
        picks = draws[f"account_subset_{size}"] if size < n else np.arange(n)[None, :]
        shares, terms = zip(*(summarize(values[i], noise[i]) for i in picks))
        share_rows.extend(curve(shares, SHARE_KEYS, ["emotion", "platform"], "accounts", size, full_shares))
        term_rows.extend(curve(terms, TERM_KEYS, ["emotion", "quantity"], "accounts", size, full_terms))
        delta = full_gaps[picks]
        means = 100 * delta.mean(1)
        significant = stats.ttest_1samp(delta, 0, axis=1).pvalue < 0.05
        both_significant = significant.all(axis=1).mean()
        for j, emotion in enumerate(OUTCOMES):
            gap_rows.append(
                (
                    size,
                    emotion,
                    means[:, j].mean(),
                    *np.percentile(means[:, j], [2.5, 97.5]),
                    np.mean(np.sign(means[:, j]) == full_direction[j]),
                    significant[:, j].mean(),
                    both_significant,
                    len(picks),
                )
            )
    gaps = pd.DataFrame(
        gap_rows,
        columns=[
            "accounts",
            "emotion",
            "gap_mean",
            "gap_lo",
            "gap_hi",
            "in_direction",
            "significant",
            "both_significant",
            "reps",
        ],
    )
    return pd.DataFrame(share_rows), pd.DataFrame(term_rows), gaps


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    k = len(MODEL)
    values = estimates.shares[:, :, :k]
    _, noise = estimates.model_gaps()
    draws = load_resampling_draws(labels, estimates.accounts)
    shares, terms, gaps = sample_accounts(values, noise, draws)
    shares.to_csv(data / "account_subsets.csv", index=False, float_format="%.5f")
    terms.to_csv(data / "decomposition_by_accounts.csv", index=False, float_format="%.5f")
    gaps.to_csv(data / "account_subset_gaps.csv", index=False, float_format="%.5f")

    ranks = np.load(Path(labels) / "matched_user/post_ranks.npy", mmap_mode="r")
    if ranks.shape != (POST_ORDERS, len(estimates.posts)):
        raise ValueError("post_ranks.npy must hold one rank per post for each saved order")
    model_terms = prepare(estimates.posts, estimates.terms.cell, model_only=True)
    shares, terms, sampling_noise, sizes = sample_posts(model_terms, values, noise, ranks)
    shares.to_csv(data / "posts_per_account.csv", index=False, float_format="%.5f")
    terms.to_csv(data / "decomposition_by_posts.csv", index=False, float_format="%.5f")
    post_sampling_noise(values, noise, sampling_noise, sizes).to_csv(
        data / "post_sampling_noise.csv", index=False, float_format="%.6g"
    )
