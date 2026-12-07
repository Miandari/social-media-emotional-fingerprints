"""Build data/table_s6c_classifier_agreement.csv (Supplementary Table 6c) from the de-identified posts.

Compares the classifier's most probable emotion with the judge's label on the judge-labelled
sample, for each classifier fold and pooled over folds. Agreement, Cohen's kappa and the
majority-class rate use four classes (sadness, fear, disgust and surprise merged into
other_emotion); the seven-class agreement is given for reference.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_topic.common import EMOTIONS, HELD_OUT_TOPICS, NONFOCAL, load_posts


def agreement(judge, classifier):
    """Agreement (%), Cohen's kappa and the majority-class rate (%) of two sets of labels."""
    counts = pd.crosstab(judge, classifier, values=np.ones(len(judge)), aggfunc="sum").fillna(0)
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


def main(labels: Path, data: Path) -> None:
    posts = load_posts(labels)
    labelled = posts.dropna(subset=["judge_label"]).copy()
    labelled["predicted"] = np.array(EMOTIONS)[
        labelled[[f"p_{e}" for e in EMOTIONS]].to_numpy().argmax(axis=1)
    ]
    four_classes = dict.fromkeys(NONFOCAL, "other_emotion")
    rows = []
    # `fold` is the classifier that scored the post; it was trained on the other three folds.
    for fold, group in [*labelled.groupby("fold"), ("pooled", labelled)]:
        pooled = fold == "pooled"
        rows.append(
            dict(
                fold=fold,
                held_out_topics="all 20" if pooled else "; ".join(HELD_OUT_TOPICS[fold]),
                training_labels=len(labelled) if pooled else len(labelled) - len(group),
                **agreement(group.judge_label.replace(four_classes), group.predicted.replace(four_classes)),
                agreement_7class_pct=100 * (group.predicted == group.judge_label).mean(),
            )
        )
    pd.DataFrame(rows).to_csv(data / "table_s6c_classifier_agreement.csv", index=False)
