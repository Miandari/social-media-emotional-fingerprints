"""Build label_correction/data/ from the de-identified labels.

label_correction.csv splits each platform mean of Figure 2 (and of the behaviour rates) into
the mean classifier share and the two mean adjustments made by the label correction.
table_s7_accounts_by_analysis.csv counts the accounts that have the shares each analysis needs.
denominator_bound.csv counts the cells in which the bound on the corrected denominator binds.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.common import PLATFORMS
from matched_user.label_correction.estimator import PLATFORM_MEASURES, account_estimates


def correction_means(estimates):
    """Mean classifier share and mean adjustments, over the accounts that have the share on
    both platforms (the same accounts as in platform_estimates.csv).

    For one account on one platform, with classifier share s = sn/sd, weight w = N/m and
    bounded corrected denominator B, the corrected share is
        s + w dn / B - s w dd / B,
    where dn and dd sum the judge-minus-classifier differences of the numerator and the
    denominator over the judge-labelled posts. The three terms are averaged separately.
    """
    parts = estimates.correction_parts
    names = estimates.names
    sn, sd, dn, dd = parts["sn"], parts["sd"], parts["dn"], parts["dd"]
    weight, denominator = parts["weight"], parts["denominator"]
    classifier = np.divide(sn, sd, out=np.zeros_like(sn), where=sd > 0)
    pieces = np.stack(
        (classifier, weight * dn / denominator, -weight * classifier * dd / denominator), axis=-1
    )
    pieces = pieces.reshape(-1, 2, len(names), 3)
    paired = np.isfinite(parts["ratio"].reshape(-1, 2, len(names))).all(axis=1)
    rows = []
    for measure in PLATFORM_MEASURES:
        j = names.index(measure)
        means = 100 * pieces[paired[:, j], :, j, :].mean(axis=0)
        for platform, components in zip(PLATFORMS, means):
            rows.append((measure, platform, paired[:, j].sum(), *components))
    return pd.DataFrame(
        rows,
        columns=[
            "measure",
            "platform",
            "accounts",
            "classifier_mean_pct",
            "numerator_adjustment_pp",
            "denominator_adjustment_pp",
        ],
    )


def denominator_bound(estimates):
    """Cells in which the corrected denominator is held at a third of, or three times, the
    classifier's count (Methods 2.4), per measure, among the cells in which the share is defined."""
    parts = estimates.correction_parts
    sd = parts["sd"]
    unbounded = np.where(sd > 0, sd, 1) + parts["dd"] * parts["weight"]
    defined = np.isfinite(parts["ratio"])
    bound = defined & (parts["denominator"] != unbounded)
    return pd.DataFrame(
        {"measure": estimates.names, "cells": defined.sum(axis=0), "cells_bound": bound.sum(axis=0)}
    )


def accounts_by_analysis(estimates):
    """Supplementary Table 7. A share is missing when the classifier expects fewer than one
    post in its denominator; an account enters an analysis only with every share it needs."""

    def on_both_platforms(name):
        return np.isfinite(estimates.share(name)).all(axis=1)

    political_and_nonpolitical = on_both_platforms("anger_political") & on_both_platforms(
        "anger_nonpolitical"
    )
    without_quote_tweets = np.isfinite(estimates.share("anger_no_quote_tweets")[:, 0])
    quote_tweet_contrast = (
        estimates.share("anger_quote_tweets_only")[:, 0] - estimates.share("anger_no_quote_tweets")[:, 0]
    )
    counts = {
        "platform_contrasts_and_gap_decomposition": on_both_platforms("anger").sum(),
        "political_estimates": on_both_platforms("anger_political").sum(),
        "nonpolitical_estimates": on_both_platforms("anger_nonpolitical").sum(),
        "correlations": political_and_nonpolitical.sum(),
        "quote_tweets_removed_series": (political_and_nonpolitical & without_quote_tweets).sum(),
        "within_account_quote_tweet_contrast": np.isfinite(quote_tweet_contrast).sum(),
    }
    table = pd.DataFrame({"analysis": list(counts), "accounts": list(counts.values())})
    table["absent"] = len(estimates.accounts) - table.accounts
    return table


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    correction_means(estimates).to_csv(data / "label_correction.csv", index=False)
    accounts_by_analysis(estimates).to_csv(data / "table_s7_accounts_by_analysis.csv", index=False)
    denominator_bound(estimates).to_csv(data / "denominator_bound.csv", index=False)
