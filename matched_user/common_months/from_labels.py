"""Build common_months/data/ (Supplementary Note 1) from the de-identified labels.

The common-month shares keep every post's cell and its N/m correction weight, but sum the
numerators, denominators and judge-minus-classifier differences only over the posts from
months in which the account posted on both platforms (post_design.csv.gz, in_common_month).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.common import bootstrap_summary
from matched_user.label_correction.estimator import account_estimates, cell_estimates, load_resampling_draws

MIN_COMMON_MONTH_POSTS = 10  # an account needs this many common-month posts on each platform
SUBSETS = ["all", "political", "nonpolitical"]
MEASURES = ["anger", "happiness", "emotional"]


def measure_name(measure, subset):
    return measure if subset == "all" else f"{measure}_{subset}"


def common_month_gaps(estimates, draws):
    """X-minus-Instagram gaps (pp) within common months, and their change from the full data."""
    terms = estimates.terms
    mask = estimates.posts.in_common_month.eq(1).to_numpy()
    common, _ = cell_estimates(terms, mask)
    counts = np.bincount(terms.cell[mask], minlength=2 * len(estimates.accounts)).reshape(-1, 2)
    rows = []
    for subset in SUBSETS:
        for measure in MEASURES:
            j = terms.names.index(measure_name(measure, subset))
            gap = 100 * (common[:, 0, j] - common[:, 1, j])
            gap[(counts < MIN_COMMON_MONTH_POSTS).any(axis=1)] = np.nan
            full_gap = 100 * (estimates.shares[:, 0, j] - estimates.shares[:, 1, j])
            for comparison, values in [("common_months", gap), ("change_from_full", gap - full_gap)]:
                boot = np.nanmean(values[draws], axis=1)
                rows.append(
                    dict(
                        comparison=comparison,
                        measure=measure,
                        subset=subset,
                        accounts=np.isfinite(values).sum(),
                        **bootstrap_summary(np.nanmean(values), boot),
                    )
                )
    return pd.DataFrame(rows)


def posting_spans(labels):
    """Median posting spans and offsets (days) for all accounts and for the common months.

    posting_spans.csv has one row per account and sample but no account key: the span of the
    account's posts on X and on Instagram and the signed difference between the median dates
    of its X and Instagram posts (positive when the X posts are more recent).
    """
    rows = []
    for sample, g in pd.read_csv(Path(labels) / "matched_user/posting_spans.csv").groupby("sample"):
        rows.append(
            dict(
                sample=sample,
                accounts=len(g),
                median_span_x_days=g.span_x_days.median(),
                median_span_instagram_days=g.span_instagram_days.median(),
                median_offset_days=g.offset_days.median(),
                offset_q1_days=g.offset_days.quantile(0.25),
                offset_q3_days=g.offset_days.quantile(0.75),
                over_90_days_pct=100 * g.offset_days.abs().gt(90).mean(),
            )
        )
    return pd.DataFrame(rows)


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    draws = load_resampling_draws(labels, estimates.accounts)["common_month_bootstrap"]
    common_month_gaps(estimates, draws).to_csv(data / "note1_common_month_gaps.csv", index=False)
    posting_spans(labels).to_csv(data / "note1_posting_spans.csv", index=False)
