"""Build data/post_subsampling.csv (Supplementary Figure 1) from the de-identified matched-topic posts.

Each topic's posts on each platform are cut to a random 100, 200, ..., 2,000 posts (all of them
when the topic has fewer), 200 times at each size. Each cut keeps 10% of its posts labelled (all
the cell's labelled posts when the cut is the whole cell), is corrected against those labels as in
the full analysis, and gives shares of anger and happiness among emotional posts. In each of the
200 repetitions these shares are averaged over the 20 topics; the file summarises the 200 averages
by platform and size.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_topic.common import CLIP_FACTOR, EMOTIONS, load_posts

SIZES = np.arange(100, 2001, 100)  # posts per topic and platform in a cut
REPEATS = 200  # repetitions at each size (Supplementary Figure 1)
SEED = 20260914  # one random stream for the whole file, consumed topic by topic, platform by platform
LABELLED_FRACTION = 0.1  # each cut keeps 10% of its posts judge-labelled, and at least one
HAPPINESS, ANGER, NEUTRAL = (EMOTIONS.index(e) for e in ("happiness", "anger", "neutral"))


def prefix(rows, n):
    """Sum of the first n rows, for each n in the array n."""
    return np.vstack([np.zeros(rows.shape[1]), rows.cumsum(axis=0)])[n]


def main(labels: Path, data: Path) -> None:
    posts = load_posts(labels)
    probabilities = posts[[f"p_{e}" for e in EMOTIONS]].to_numpy()
    judge = posts.judge_label.to_numpy()
    rng = np.random.default_rng(SEED)
    # Sum over topics of each cut's shares (%), by platform: repetitions x sizes x (anger, happiness).
    sums = {}
    for (_, platform), cell in posts.groupby(["topic", "platform"]):
        ids = cell.index.to_numpy()
        cell_probabilities, cell_judge = probabilities[ids], judge[ids]
        labelled = pd.notna(cell_judge)
        # Classifier predictions and judge indicators for anger, happiness and "emotional".
        prediction = np.column_stack(
            [
                cell_probabilities[:, ANGER],
                cell_probabilities[:, HAPPINESS],
                1 - cell_probabilities[:, NEUTRAL],
            ]
        )
        reference = np.column_stack(
            [
                cell_judge[labelled] == "anger",
                cell_judge[labelled] == "happiness",
                cell_judge[labelled] != "neutral",
            ]
        )
        sampled, unsampled = prediction[labelled], prediction[~labelled]
        residual = reference - sampled
        take = np.minimum(SIZES, len(cell))  # posts in the cut at each size
        labelled_per_cut = np.where(
            take == len(cell), labelled.sum(), np.maximum(1, np.rint(take * LABELLED_FRACTION))
        ).astype(int)
        weight = take / labelled_per_cut  # correction weight of each cut: its posts over its labelled posts
        totals = sums.setdefault(platform, np.zeros((REPEATS, len(SIZES), 2)))
        for repeat in range(REPEATS):
            # One random order of the labelled and one of the unlabelled posts per repetition; the
            # cut at each size takes the first posts of each order, so cuts of one repetition overlap.
            labelled_order = rng.permutation(len(sampled))
            unlabelled_order = rng.permutation(len(unsampled))
            expected = prefix(sampled[labelled_order], labelled_per_cut) + prefix(
                unsampled[unlabelled_order], take - labelled_per_cut
            )
            corrected = expected + prefix(residual[labelled_order], labelled_per_cut) * weight[:, None]
            emotional = np.clip(corrected[:, 2], expected[:, 2] / CLIP_FACTOR, CLIP_FACTOR * expected[:, 2])
            totals[repeat] += 100 * corrected[:, :2] / emotional[:, None]
    rows = []
    for platform, totals in sums.items():
        totals /= posts.loc[posts.platform == platform, "topic"].nunique()
        for j, size in enumerate(SIZES):
            for i, emotion in enumerate(["anger", "happiness"]):
                values = totals[:, j, i]
                lo, hi = np.percentile(values, [2.5, 97.5])
                rows.append(
                    dict(
                        posts_per_cell=size,
                        platform=platform,
                        emotion=emotion,
                        mean=values.mean(),
                        lo=lo,
                        hi=hi,
                        reps=len(values),
                    )
                )
    pd.DataFrame(rows).to_csv(data / "post_subsampling.csv", index=False)
