"""Figure 1, Supplementary Tables 1 and 5 and Supplementary Notes 7.1 and 7.3, from the emotion totals.

Every share is computed for each topic on each platform and then averaged over the 20 topics, so
that each topic weighs the same (Methods 3.2).
"""

from pathlib import Path

import pandas as pd

from matched_topic.common import CLIP_FACTOR, FOCAL_CONTRASTS, NONFOCAL, PLATFORMS, holm, mean_ci, paired_test
from matched_topic.emotion_profiles.figures import fig1

# Each set of contrasts compares X with Instagram, Bluesky with Instagram and X with Bluesky.
PAIRS = (("x", "instagram"), ("bluesky", "instagram"), ("x", "bluesky"))


def topic_shares(totals: pd.DataFrame) -> pd.DataFrame:
    """Corrected shares (%) for each topic on each platform.

    Each corrected count is the classifier's count plus the judge-minus-classifier residuals on
    the judge-labelled sample, scaled up to all posts (Methods 2.4, equation 1). The corrected
    number of emotional posts is kept within CLIP_FACTOR of the classifier's count.
    """
    weight = totals.posts / totals.judge_sample

    def corrected(name):
        return totals[f"classifier_{name}_sum"] + weight * totals[f"judge_minus_classifier_{name}_sum"]

    expected = totals.classifier_emotional_sum
    emotional = corrected("emotional").clip(expected / CLIP_FACTOR, expected * CLIP_FACTOR)
    shares = totals[["topic", "platform"]].copy()
    for emotion in ["anger", "happiness", *NONFOCAL]:
        shares[emotion] = 100 * corrected(emotion) / emotional
    shares["other_emotion"] = shares[list(NONFOCAL)].sum(axis=1)
    shares["emotional"] = 100 * emotional / totals.posts
    # Supplementary Note 7.3: anger and happiness as shares of all posts.
    for emotion in ["anger", "happiness"]:
        shares[f"{emotion}_of_all_posts"] = 100 * corrected(emotion) / totals.posts
    return shares


def platform_profiles(shares: pd.DataFrame, measures) -> pd.DataFrame:
    """Mean of each measure over topics on each platform, with a t-based 95% interval."""
    rows = []
    for platform in PLATFORMS:
        group = shares[shares.platform == platform]
        for measure in measures:
            rows.append(dict(measure=measure, platform=platform, **mean_ci(group[measure])))
    return pd.DataFrame(rows)


def contrasts(shares: pd.DataFrame, measures) -> pd.DataFrame:
    """Paired contrasts across topics, Holm-adjusted within the family of all rows returned."""
    wide = shares.pivot(index="topic", columns="platform")
    rows = []
    for measure in measures:
        for a, b in PAIRS:
            # Happiness among emotional posts is reported as Instagram minus X and Instagram minus
            # Bluesky; the X–Bluesky contrast stays X minus Bluesky.
            if measure == "happiness" and b == "instagram":
                a, b = b, a
            difference = wide[measure][a] - wide[measure][b]
            rows.append(dict(measure=measure, platform_a=a, platform_b=b, **paired_test(difference)))
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p)
    return table


def posts_per_topic(totals: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 5."""
    counts = totals.pivot(index="topic", columns="platform", values="posts")[list(PLATFORMS)]
    counts["all_platforms"] = counts.sum(axis=1)
    counts.loc["All topics"] = counts.sum()
    return counts


def label_noise(totals: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Note 7.1: the part of each focal contrast's across-topic variance that is
    sampling noise from labelling only a sample of each topic's posts."""
    rows = []
    for emotion, a, b in FOCAL_CONTRASTS:
        variances = totals.pivot(index="topic", columns="platform", values=f"label_variance_{emotion}")
        wide = shares.pivot(index="topic", columns="platform", values=emotion)
        # The two platforms are sampled independently, so their variances add (pp squared).
        noise = 100**2 * (variances[a] + variances[b]).mean()
        across_topics = (wide[a] - wide[b]).var(ddof=1)
        rows.append(
            dict(
                emotion=emotion,
                platform_a=a,
                platform_b=b,
                sampling_variance_pp2=noise,
                topic_variance_pp2=across_topics,
                label_noise_pct=100 * noise / across_topics,
            )
        )
    return pd.DataFrame(rows)


def nonfocal_emotions(shares: pd.DataFrame, focal_family: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 1. The four non-focal emotions form a family of twelve contrasts; their
    total ("other emotions") keeps the p-values of Figure 1's family of nine."""
    profiles = platform_profiles(shares, [*NONFOCAL, "other_emotion"])
    profiles = profiles.rename(columns={"platform": "platform_a"})
    profiles.insert(2, "platform_b", None)
    other = focal_family[focal_family.measure == "other_emotion"]
    return pd.concat([profiles, contrasts(shares, NONFOCAL), other])


def main(data: Path, output: Path) -> None:
    totals = pd.read_csv(data / "emotion_totals.csv")
    posts_per_topic(totals).to_csv(output / "table_s5_posts_per_topic.csv")
    shares = topic_shares(totals)
    shares.to_csv(output / "topic_shares.csv", index=False)
    label_noise(totals, shares).to_csv(output / "note7_1_label_noise.csv", index=False)

    profiles = platform_profiles(shares, ["anger", "happiness", "other_emotion", "emotional"])
    fig1(profiles, output / "fig1_emotion_profiles.pdf")
    profiles.to_csv(output / "fig1_platform_profiles.csv", index=False)
    # Two Holm families: the nine contrasts of the three emotions, and the three of "emotional".
    family = contrasts(shares, ["anger", "happiness", "other_emotion"])
    pd.concat([family, contrasts(shares, ["emotional"])]).to_csv(
        output / "fig1_platform_contrasts.csv", index=False
    )
    contrasts(shares, ["anger_of_all_posts", "happiness_of_all_posts"]).drop(columns="p_holm").to_csv(
        output / "note7_3_all_post_contrasts.csv", index=False
    )
    nonfocal_emotions(shares, family).to_csv(output / "table_s1_nonfocal_emotions.csv", index=False)
