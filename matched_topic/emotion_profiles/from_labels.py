"""Build data/emotion_totals.csv from the de-identified matched-topic posts.

The label correction (Methods 2.4, equation 1) needs, for each topic on each platform, the
classifier's expected count of posts in each emotion over all posts, and the summed difference
between the judge's labels and the classifier's probabilities over the judge-labelled sample.
The file also carries the sampling variance of the corrected anger and happiness shares
(Supplementary Note 7.1).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_topic.common import CLIP_FACTOR, EMOTIONS, load_posts

PROBABILITIES = [f"p_{emotion}" for emotion in EMOTIONS]
HAPPINESS, ANGER, NEUTRAL = (EMOTIONS.index(e) for e in ("happiness", "anger", "neutral"))


def cell_totals(topic, platform, probabilities, judge, labelled):
    """Totals for one topic on one platform.

    probabilities: the classifier's seven probabilities for each of the cell's posts;
    judge: the judge's label for each post (missing outside the sample); labelled: the sample.
    """
    posts, sample = len(judge), labelled.sum()
    row = dict(topic=topic, platform=platform, posts=posts, judge_sample=sample)
    for j, emotion in enumerate(EMOTIONS):
        # The neutral column is turned into its complement, "emotional".
        if emotion == "neutral":
            name, prediction, reference = "emotional", 1 - probabilities[:, j], judge[labelled] != emotion
        else:
            name, prediction, reference = emotion, probabilities[:, j], judge[labelled] == emotion
        row[f"classifier_{name}_sum"] = prediction.sum()
        row[f"judge_minus_classifier_{name}_sum"] = (reference - prediction[labelled]).sum()

    # Delta-method sampling variance of each corrected share of emotional posts, as a squared
    # fraction: N^2 (1/m - 1/N) S_r^2 / B^2 (Supplementary Note 7.1).
    emotional_residual = (judge[labelled] != "neutral") - (1 - probabilities[labelled, NEUTRAL])
    expected = row["classifier_emotional_sum"]
    denominator = np.clip(
        expected + posts / sample * emotional_residual.sum(), expected / CLIP_FACTOR, expected * CLIP_FACTOR
    )
    for emotion, index in [("anger", ANGER), ("happiness", HAPPINESS)]:
        residual = (judge[labelled] == emotion) - probabilities[labelled, index]
        share = (probabilities[:, index].sum() + posts / sample * residual.sum()) / denominator
        spread = (residual - share * emotional_residual).var(ddof=1)
        row[f"label_variance_{emotion}"] = (posts / denominator) ** 2 * (1 / sample - 1 / posts) * spread
    return row


def main(labels: Path, data: Path) -> None:
    posts = load_posts(labels)
    probabilities = posts[PROBABILITIES].to_numpy()
    judge = posts.judge_label.to_numpy()
    rows = []
    for (topic, platform), cell in posts.groupby(["topic", "platform"]):
        ids = cell.index.to_numpy()
        rows.append(cell_totals(topic, platform, probabilities[ids], judge[ids], pd.notna(judge[ids])))
    pd.DataFrame(rows).to_csv(data / "emotion_totals.csv", index=False)
