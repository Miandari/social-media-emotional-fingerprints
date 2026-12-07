"""Supplementary Figures 1–3: varying the posts per topic and the topics included.

Figure S1 plots the post subsampling in data/. Figures S2 and S3 resample the 20 topics' corrected
shares, which come from ../emotion_profiles/data/emotion_totals.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from matched_topic.common import FOCAL_CONTRASTS, PLATFORMS, mean_ci, paired_test
from matched_topic.emotion_profiles.analysis import platform_profiles, topic_shares
from matched_topic.sensitivity.figures import figS1, figS2, figS3

SUBSETS = 1000  # random topic subsets per size; the single subset of all 20 topics is drawn once
# The platform shares (Figure S2b–d) and the focal contrasts (Figure S2a) use independent random
# subsets of the same sizes, from two random streams. Each of the four contrasts draws its own
# subsets in turn from the second stream.
SHARE_SEED = [20260914, 5]
CONTRAST_SEED = [20260914, 55]
# Smallest topic subset whose paired t-test is reported in Supplementary Figure 2a, which covers
# three to twenty topics; smaller subsets leave significant_in_direction blank.
MIN_TOPICS_FOR_TEST = 3


def random_subsets(rng, k, n):
    """Random subsets of k of the n topics, as rows of topic positions."""
    return np.argsort(rng.random((SUBSETS if k < n else 1, n)), axis=1)[:, :k]


def topic_subsets(shares):
    """Figure S2 (platform shares and focal contrasts in random topic subsets) and Figure S3
    (each focal contrast with one topic left out)."""
    wide = shares.pivot(index="topic", columns="platform")
    n = len(wide)
    rng = np.random.default_rng(SHARE_SEED)
    rows = []
    for k in range(1, n + 1):
        picks = random_subsets(rng, k, n)
        for emotion in ("anger", "happiness"):
            for platform in PLATFORMS:
                full = wide[emotion][platform].to_numpy()
                values = full[picks].mean(axis=1)
                rows.append(
                    (k, emotion, platform, values.mean(), *np.percentile(values, [2.5, 97.5]), full.mean())
                )
    profiles = pd.DataFrame(
        rows, columns=["topics", "emotion", "platform", "mean", "lo", "hi", "full_sample"]
    )

    rows, left_out = [], []
    rng = np.random.default_rng(CONTRAST_SEED)
    for emotion, a, b in FOCAL_CONTRASTS:
        contrast = dict(emotion=emotion, platform_a=a, platform_b=b)
        differences = wide[emotion][a] - wide[emotion][b]
        full = mean_ci(differences)
        for topic in wide.index:
            left_out.append(
                dict(
                    **contrast,
                    left_out=topic,
                    full_sample=full["estimate"],
                    full_sample_ci_lo=full["ci_lo"],
                    full_sample_ci_hi=full["ci_hi"],
                    **paired_test(differences.drop(topic)),
                )
            )
        for k in range(1, n + 1):
            v = differences.to_numpy()[random_subsets(rng, k, n)]
            direction = v.mean(1) > 0
            significant_in_direction = (
                (direction & (stats.ttest_1samp(v, 0, axis=1).pvalue < 0.05)).mean()
                if k >= MIN_TOPICS_FOR_TEST
                else np.nan
            )
            rows.append(
                dict(
                    topics=k,
                    **contrast,
                    in_direction=direction.mean(),
                    significant_in_direction=significant_in_direction,
                )
            )
    return profiles, pd.DataFrame(rows), pd.DataFrame(left_out)


def main(data: Path, output: Path) -> None:
    totals = pd.read_csv(data.parent.parent / "emotion_profiles" / "data" / "emotion_totals.csv")
    shares = topic_shares(totals)
    full_sample = (
        platform_profiles(shares, ["anger", "happiness"]).set_index(["measure", "platform"]).estimate
    )

    subsampling = pd.read_csv(data / "post_subsampling.csv")
    subsampling["full_sample"] = [
        full_sample[e, p] for e, p in zip(subsampling.emotion, subsampling.platform)
    ]
    subsampling.to_csv(output / "figS1_values.csv", index=False)
    figS1(subsampling, output / "figS1_posts_per_topic.pdf")

    profiles, contrasts, left_out = topic_subsets(shares)
    profiles.to_csv(output / "figS2_profiles.csv", index=False)
    contrasts.to_csv(output / "figS2_contrasts.csv", index=False)
    left_out.to_csv(output / "figS3_values.csv", index=False)
    figS2(profiles, contrasts, output / "figS2_topic_subsets.pdf")
    figS3(left_out, output / "figS3_leave_one_out.pdf")
