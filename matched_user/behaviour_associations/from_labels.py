"""Build behaviour_associations/data/ from the de-identified labels.

For every correlation in Figures 3 and 4 this writes the moments across accounts after
subtracting each account's label-sampling error variances and covariances (Methods 3.4,
Supplementary Note 7.2), and the bootstrap interval and p-value of the correlation. Also
writes the within-account quote-tweet contrast, the share of quote-tweets that are directed,
the x-range of each fitted line, and renders the account point layers of Figures 3 and 4.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.behaviour_associations import analysis
from matched_user.common import OUTCOMES, SCOPES, bootstrap_p, bootstrap_summary
from matched_user.label_correction.estimator import account_estimates

# Behaviours correlated with anger and happiness (Figures 3 and 4, and quote-tweeting as a
# share of all X posts in the Results), and the post subsets over which the emotion share is taken.
CORRELATED_BEHAVIOURS = ("reactivity", "self_presentation", "quote_tweeting_of_all_posts")
SERIES_NAMES = ("all", "political", "nonpolitical", "no_quote_tweets")
# Weights on (X, Instagram) that make each scope's account value.
WEIGHTS = {"x": (1, 0), "instagram": (0, 1), "x_minus_instagram": (1, -1)}
# x_mean and y_mean are released to 3 decimals of a fraction (0.1 pp). These means are over
# 601 accounts, and platform_estimates.csv gives several of the same shares over all 602, so at
# full precision 602 x mean602 - 601 x mean601 would return the one excluded account's share.
# Rounded, that difference is uncertain by up to 601 x 0.0005, about 0.3 (30 pp). The variances
# and covariance keep full precision: every correlation and slope comes from them alone, and
# only the intercepts of the fitted lines (which use the means) move, by at most 0.07 pp here.
MEAN_DECIMALS = 3
# Each fitted line in Figures 3 and 4 runs across the accounts' range of the behaviour. Its ends
# are rounded to whole percentage points, because the exact ends are single accounts' values.
LINE_END_DECIMALS = 0


def measure(name, series):
    return name if series == "all" else f"{name}_{series}"


def association(estimates, eligible, behaviour, emotion, series, scope):
    """Noise-corrected moments of one behaviour and one emotion across accounts.

    The emotion share is taken over all, political or non-political emotional posts, or
    over the posts that are not quote-tweets; the behaviour share is unchanged except in the
    quote-tweets-removed series, which recomputes both on X (Instagram has no quote-tweets).
    Quote-tweeting as a share of all posts is used on X only, also for the X − Instagram gap.
    """
    names, values, covariance = estimates.names, estimates.shares, estimates.covariance
    emotion_weights = WEIGHTS[scope]
    behaviour_weights = WEIGHTS["x"] if behaviour == "quote_tweeting_of_all_posts" else WEIGHTS[scope]
    x_names = [measure(behaviour, "no_quote_tweets") if series == "no_quote_tweets" else behaviour, behaviour]
    y_names = [measure(emotion, series), measure(emotion, "all" if series == "no_quote_tweets" else series)]
    xi, yi = [list(map(names.index, pair)) for pair in (x_names, y_names)]

    def account_value(columns, coeff):
        return sum(w * values[:, p, columns[p]] for p, w in enumerate(coeff) if w)

    def label_covariance(a, b, wa, wb):
        return sum(wa[p] * wb[p] * covariance[:, p, a[p], b[p]] for p in (0, 1))

    x = account_value(xi, behaviour_weights)
    y = account_value(yi, emotion_weights)
    xx = x * x - label_covariance(xi, xi, behaviour_weights, behaviour_weights)
    yy = y * y - label_covariance(yi, yi, emotion_weights, emotion_weights)
    xy = x * y - label_covariance(xi, yi, behaviour_weights, emotion_weights)
    keep = eligible & np.isfinite(x) & np.isfinite(y)
    terms = np.where(keep[:, None], np.column_stack([x, y, xx, yy, xy]), np.nan)

    def correlation(moments):
        mx, my, xx, yy, xy = moments.T
        vx, vy, cov = xx - mx * mx, yy - my * my, xy - mx * my
        return np.clip(cov / np.sqrt(vx * vy), -1, 1)

    draws = correlation(np.nanmean(terms[estimates.resamples], axis=1))
    mx, my, xx, yy, xy = np.nanmean(terms, axis=0)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    row = dict(
        behaviour=behaviour,
        emotion=emotion,
        scope=scope,
        series=series,
        accounts=keep.sum(),
        x_mean=round(mx, MEAN_DECIMALS),
        y_mean=round(my, MEAN_DECIMALS),
        x_variance=xx - mx * mx,
        y_variance=yy - my * my,
        covariance=xy - mx * my,
        ci_lo=lo,
        ci_hi=hi,
        p_boot=bootstrap_p(draws),
    )
    return row, (x[keep], y[keep])


def associations(estimates):
    """Every correlation of Figures 3 and 4 and of the quote-tweeting results, the x-range of
    each panel's fitted lines, and each panel's account points (in percent)."""
    # The same accounts enter every series: those with political and non-political shares
    # on both platforms (Supplementary Table 7).
    eligible = np.isfinite(
        estimates.shares[:, :, [estimates.names.index(m) for m in ("anger_political", "anger_nonpolitical")]]
    ).all((1, 2))
    rows, ranges, points = [], [], {}
    for behaviour in CORRELATED_BEHAVIOURS:
        quote_tweeting = behaviour == "quote_tweeting_of_all_posts"
        for emotion in OUTCOMES:
            for scope in SCOPES:
                if scope == "instagram" and quote_tweeting:
                    continue
                if quote_tweeting:
                    series = ["all"]
                elif scope == "instagram":
                    series = SERIES_NAMES[:3]  # no quote-tweets to remove
                else:
                    series = SERIES_NAMES
                for name in series:
                    row, (x, y) = association(estimates, eligible, behaviour, emotion, name, scope)
                    rows.append(row)
                    if name == "all" and not quote_tweeting:
                        panel = analysis.panel_name(behaviour, emotion, scope)
                        points[panel] = (100 * x, 100 * y)
                        ranges.append(
                            (
                                panel,
                                behaviour,
                                emotion,
                                scope,
                                len(x),
                                round(100 * x.min(), LINE_END_DECIMALS),
                                round(100 * x.max(), LINE_END_DECIMALS),
                            )
                        )
    ranges = pd.DataFrame(
        ranges,
        columns=["panel", "behaviour", "emotion", "scope", "accounts", "line_start_pct", "line_end_pct"],
    )
    return pd.DataFrame(rows), ranges, points


def quote_tweet_contrast(estimates):
    """Within each account's X posts, anger and happiness among emotional quote-tweets minus
    among its other emotional posts (Methods 3.4)."""
    rows = []
    for emotion in OUTCOMES:
        difference = (
            estimates.share(f"{emotion}_quote_tweets_only")[:, 0]
            - estimates.share(f"{emotion}_no_quote_tweets")[:, 0]
        )
        rows.append(
            dict(
                emotion=emotion,
                accounts=np.isfinite(difference).sum(),
                **bootstrap_summary(
                    100 * np.nanmean(difference),
                    100 * np.nanmean(difference[estimates.resamples], axis=1),
                ),
            )
        )
    return pd.DataFrame(rows)


def directed_quote_tweets(estimates):
    """Percentage of emotional quote-tweets on X that were also rated reactive (directed at a
    target), from the label-corrected shares, as a ratio of the account means. Both means are
    over the accounts that have the quote-tweet share on X (all 602 in the released labels; the
    undirected share has the same base, so it is present for the same accounts)."""
    quote_tweeting = estimates.share("quote_tweeting")[:, 0]
    directed = quote_tweeting - estimates.share("undirected_quote_tweeting")[:, 0]
    have = np.isfinite(quote_tweeting) & np.isfinite(directed)
    return pd.DataFrame([dict(directed_share_pct=100 * directed[have].mean() / quote_tweeting[have].mean())])


def main(labels: Path, data: Path) -> None:
    estimates = account_estimates(labels)
    moments, ranges, points = associations(estimates)
    moments.to_csv(data / "association_moments.csv", index=False)
    ranges.to_csv(data / "line_ranges.csv", index=False)
    quote_tweet_contrast(estimates).to_csv(data / "quote_tweet_contrast.csv", index=False)
    directed_quote_tweets(estimates).to_csv(data / "directed_quote_tweets.csv", index=False)
    analysis.draw(data, points=points)
