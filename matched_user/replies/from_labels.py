"""Build replies/data/ (Supplementary Note 5) from the de-identified labels.

x_with_replies.csv.gz lists every X post of the main analysis (with its row_number) and every
in-window X reply of the same accounts (row_number blank), each with the judge's emotion label;
replies also carry the judge's reactivity and self-presentation labels. Every reply was
labelled by the judge, so replies enter each account's X shares as fully observed counts added
to the classifier sums, while the main posts keep their own label correction.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.common import OUTCOMES
from matched_user.gap_decomposition.model import moments, summary
from matched_user.label_correction.estimator import account_estimates, cell_estimates, post_ratios, prepare


def load_replies(labels, posts):
    """Read x_with_replies.csv.gz and check it against the main X posts."""
    sample = pd.read_csv(Path(labels) / "matched_user/x_with_replies.csv.gz")
    if set(sample.account_id) != set(posts.account_id):
        raise ValueError("The reply-inclusive file must cover the same accounts")
    if not sample.judge_emotion_label.isin(["anger", "happiness", "other_emotion", "neutral"]).all():
        raise ValueError("Missing or invalid judge emotion label")
    if not sample.is_quote.isin([0, 1]).all() or not sample.is_reply.isin([0, 1]).all():
        raise ValueError("Missing or invalid quote or reply flag")
    replies = sample.is_reply.eq(1).to_numpy()
    if not np.array_equal(replies, sample.row_number.isna()):
        raise ValueError("Only replies may lack a row_number")
    for column in ["judge_reactivity_label", "judge_self_presentation_label"]:
        if not sample.loc[replies, column].isin([0, 1]).all():
            raise ValueError(f"Missing or invalid {column} on a reply")
    retained = sample.loc[~replies].astype({"row_number": int}).set_index("row_number")
    main_x = posts.loc[posts.platform.eq("x")].set_index("row_number")
    if retained.index.has_duplicates or set(retained.index) != set(main_x.index):
        raise ValueError("The reply-inclusive file must list every main X post exactly once")
    for column in ["account_id", "is_quote"]:
        if not np.array_equal(retained[column], main_x.loc[retained.index, column]):
            raise ValueError(f"Non-reply {column} differs from the main X posts")
    return sample, replies


def refits(gaps, noise, resamples):
    """The anger and happiness rows of Supplementary Table 2 for the full sample (row 0) and
    every bootstrap resample (rows 1 to 2,000)."""
    fits = [summary(*moments(gaps, noise)), *(summary(*moments(gaps[i], noise[i])) for i in resamples)]
    keys = [key for key in fits[0] if key[0] in OUTCOMES]
    return keys, np.array([[fit[key] for key in keys] for fit in fits])


def decomposition(estimates, sample, replies):
    """The gap decomposition without and with replies, and the paired change, from the same
    2,000 account resamples."""
    accounts, posts = estimates.accounts, estimates.posts
    terms = prepare(posts, estimates.terms.cell, model_only=True)
    without = cell_estimates(terms)
    added = sample.loc[replies]
    reply_cell = 2 * pd.Index(accounts).get_indexer(added.account_id)  # X cells
    _, numerator, denominator = post_ratios(added, judge=True, model_only=True)

    def totals(values):
        return np.stack([np.bincount(reply_cell, v, minlength=2 * len(accounts)) for v in values.T], axis=1)

    with_replies = cell_estimates(terms, census_totals=(totals(numerator), totals(denominator)))
    fits = []
    for shares, covariance in [without, with_replies]:
        keys, values = refits(shares[:, 0] - shares[:, 1], covariance.sum(axis=1), estimates.resamples)
        fits.append(values)
    rows = []
    for comparison, values in zip(
        ["without_replies", "with_replies", "paired_change"], [*fits, fits[1] - fits[0]]
    ):
        lo, hi = np.percentile(values[1:], [2.5, 97.5], axis=0)
        for k, (emotion, quantity) in enumerate(keys):
            rows.append((comparison, len(accounts), emotion, quantity, values[0, k], lo[k], hi[k]))
    columns = ["comparison", "accounts", "emotion", "quantity", "estimate", "ci_lo", "ci_hi"]
    return pd.DataFrame(rows, columns=columns)


def post_type_contrasts(sample, replies, accounts, resamples):
    """Each emotion's share of an account's emotional replies, quote-tweets and other X posts
    (judge labels throughout), and the within-account differences between them (pp).

    A reply that embeds a quote counts as a reply here; quote-tweets are non-reply quotes.
    Each mean is over the accounts with at least one emotional post of the type (or of both
    types, for a difference).
    """
    types = np.where(replies, "reply", np.where(sample.is_quote, "quote_tweet", "other"))
    rows = []
    for emotion in OUTCOMES:
        shares = {}
        for name in ["reply", "quote_tweet", "other"]:
            subset = sample.loc[types == name]
            emotional = subset.loc[subset.judge_emotion_label.ne("neutral")]
            share = emotional.judge_emotion_label.eq(emotion).groupby(emotional.account_id).mean()
            shares[name] = 100 * share.reindex(accounts).to_numpy()
        for name, values in [
            *shares.items(),
            ("reply_minus_quote_tweet", shares["reply"] - shares["quote_tweet"]),
            ("reply_minus_other", shares["reply"] - shares["other"]),
        ]:
            lo, hi = np.percentile(np.nanmean(values[resamples], axis=1), [2.5, 97.5])
            posts = int((types == name).sum()) if name in shares else None
            authors = sample.loc[types == name, "account_id"].nunique() if name in shares else None
            rows.append(
                (emotion, name, posts, authors, np.isfinite(values).sum(), np.nanmean(values), lo, hi)
            )
    columns = [
        "emotion",
        "post_type",
        "posts",
        "accounts_with_posts",
        "accounts",
        "estimate",
        "ci_lo",
        "ci_hi",
    ]
    table = pd.DataFrame(rows, columns=columns)
    return table.astype({"posts": "Int64", "accounts_with_posts": "Int64"})


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    sample, replies = load_replies(labels, estimates.posts)
    decomposition(estimates, sample, replies).to_csv(data / "note5_decomposition.csv", index=False)
    post_type_contrasts(sample, replies, estimates.accounts, estimates.resamples).to_csv(
        data / "note5_post_type_contrasts.csv", index=False
    )
