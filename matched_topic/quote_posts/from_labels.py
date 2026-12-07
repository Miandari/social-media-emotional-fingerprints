"""Build data/quote_post_totals.csv from the de-identified matched-topic posts.

For each topic on X and Bluesky, the corrected numbers of emotional and angry posts among
quote-posts and among other posts. Only posts whose quote status is recorded enter (it is never
recorded on Instagram). Both groups use their topic and platform's correction weight: posts with a
recorded quote status over the judge-labelled posts among them. The corrected number of emotional
posts is bounded as in the full analysis (CLIP_FACTOR in ../common.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matched_topic.common import CLIP_FACTOR, load_posts


def main(labels: Path, data: Path) -> None:
    posts = load_posts(labels)
    known = posts.dropna(subset=["is_quote"])
    rows = []
    for (topic, platform), cell in known.groupby(["topic", "platform"]):
        weight = len(cell) / cell.judge_label.notna().sum()
        for is_quote, group in cell.groupby("is_quote"):
            labelled = group.dropna(subset=["judge_label"])
            expected = (1 - group.p_neutral).sum()
            emotional = (
                expected + weight * ((labelled.judge_label != "neutral") - (1 - labelled.p_neutral)).sum()
            )
            anger = (
                group.p_anger.sum() + weight * ((labelled.judge_label == "anger") - labelled.p_anger).sum()
            )
            rows.append(
                dict(
                    platform=platform,
                    topic=topic,
                    post_type="quote" if is_quote else "other",
                    posts=len(group),
                    corrected_emotional=np.clip(emotional, expected / CLIP_FACTOR, CLIP_FACTOR * expected),
                    corrected_anger=anger,
                )
            )
    pd.DataFrame(rows).to_csv(data / "quote_post_totals.csv", index=False)
