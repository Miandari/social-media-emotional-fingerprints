"""Build judge_and_classifier/data/ from the de-identified labels.

cohort_counts.csv: posts per account on each platform and the judge-labelled sample (Methods 1.2).
table_s6b_classifier_agreement.csv: the cohort classifier against the judge (Supplementary Table 6b).
judge_retest_counts.csv: agreement counts for the judge re-runs (Supplementary Table 6a).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.label_correction.estimator import account_estimates

POST_CAP = 200  # most recent non-reply posts per account and platform (Methods 1.2)
# Construct name in the tables, and the column suffix in the labels.
CONSTRUCTS = {
    "emotion": "emotion",
    "self_presentation": "self_presentation",
    "reactivity": "reactivity",
    "political_relevance": "political",
}
# Codes of judge_retest.csv, as numbered in the emotion prompt (Supplementary Note 3).
EMOTION_CODES = {
    1: "happiness",
    2: "sadness",
    3: "anger",
    4: "fear",
    5: "disgust",
    6: "surprise",
    7: "neutral",
}
OTHER_EMOTION = 8  # sadness, fear, disgust and surprise merged in the four-class comparison


def cohort_counts(posts):
    """Accounts, posts and posts per account on each platform, and the judge-labelled sample
    (Methods 1.2, "Final cohort"; Methods 2.4)."""
    cells = posts.groupby(["account_id", "platform"]).size()
    labelled = posts.dropna(subset=["judge_emotion_label"])
    rows = []
    for platform, counts in cells.groupby(level="platform"):
        rows.append(
            dict(
                platform=platform,
                accounts=len(counts),
                posts=counts.sum(),
                min_posts=counts.min(),
                q1=counts.quantile(0.25),
                median=counts.median(),
                q3=counts.quantile(0.75),
                max_posts=counts.max(),
                accounts_at_cap=counts.eq(POST_CAP).sum(),
                judge_labels=labelled.platform.eq(platform).sum(),
            )
        )
    return pd.DataFrame(rows)


def agreement(judge, classifier, weight):
    """Weighted agreement, Cohen's kappa and majority-class rate of two sets of labels."""
    counts = pd.crosstab(judge, classifier, values=weight, aggfunc="sum").fillna(0)
    labels = counts.index.union(counts.columns)
    counts = counts.reindex(index=labels, columns=labels, fill_value=0).to_numpy()
    frequencies = counts / counts.sum()
    observed = frequencies.trace()
    chance = frequencies.sum(axis=0) @ frequencies.sum(axis=1)
    return dict(
        posts=len(judge),
        agreement_pct=100 * observed,
        kappa=(observed - chance) / (1 - chance),
        majority_class_pct=100 * frequencies.sum(axis=1).max(),
    )


def classifier_agreement(posts):
    """The classifier's most probable label against the judge's, on the judge-labelled posts.

    Held-out posts (no classifier was trained on them) and all labelled posts are weighted
    to the sample design: each post counts as the account's posts on that platform divided
    by its posts in the sample being scored. Training posts, each scored by the classifier
    of the other fold, are unweighted.
    """
    cells = posts.groupby(["account_id", "platform"]).size()
    labelled = posts.dropna(subset=["judge_emotion_label"])
    samples = {
        "all_labelled_posts": labelled,
        "held_out_posts": labelled[labelled.in_training == 0],
        "training_posts_scored_by_other_fold": labelled[labelled.in_training == 1],
    }
    rows = []
    for construct, column in CONSTRUCTS.items():
        for scored_on, frame in samples.items():
            weight = np.ones(len(frame))
            if scored_on != "training_posts_scored_by_other_fold":
                keys = ["account_id", "platform"]
                sample_size = frame.groupby(keys).size()
                weight = (cells / sample_size).reindex(pd.MultiIndex.from_frame(frame[keys])).to_numpy()
            rows.append(
                dict(
                    construct=construct,
                    scored_on=scored_on,
                    **agreement(frame[f"judge_{column}_label"], frame[f"classifier_{column}_label"], weight),
                )
            )
    return pd.DataFrame(rows)


def judge_retest(labels):
    """Agreement counts between the original judge labels and two later runs, with seven
    classes and with the four classes of the analysis (Supplementary Table 6a).

    Every cell of judge_retest.csv must hold a code from 1 to 7; a blank or any other value
    stops the build rather than being counted as a disagreement.
    """
    retest = pd.read_csv(Path(labels) / "matched_user/judge_retest.csv")
    if not retest.isin(list(EMOTION_CODES)).all().all():
        raise ValueError("Unexpected code in judge_retest.csv")
    merge = {
        code: OTHER_EMOTION
        for code, name in EMOTION_CODES.items()
        if name in ("sadness", "fear", "disgust", "surprise")
    }
    rows = []
    for first, second in [("stored", "run_a"), ("stored", "run_b"), ("run_a", "run_b")]:
        for classes in [4, 7]:
            scored = retest.replace(merge) if classes == 4 else retest
            rows.append(
                dict(
                    first=first,
                    second=second,
                    classes=classes,
                    posts=len(scored),
                    agreements=scored[first].eq(scored[second]).sum(),
                )
            )
    return pd.DataFrame(rows)


def main(labels: Path, data: Path) -> None:
    posts = account_estimates(labels).posts
    cohort_counts(posts).to_csv(data / "cohort_counts.csv", index=False)
    classifier_agreement(posts).to_csv(data / "table_s6b_classifier_agreement.csv", index=False)
    judge_retest(labels).to_csv(data / "judge_retest_counts.csv", index=False)
