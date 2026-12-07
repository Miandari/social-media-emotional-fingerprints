"""Definitions and tests shared by the matched-topic analyses.

Every cross-platform test treats the topic as the unit of analysis and weights the 20 topics
equally (Methods 3.2).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PLATFORMS = ("x", "bluesky", "instagram")
# Classifier probability columns, in the order of the judge's seven categories.
EMOTIONS = ("happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral")
NONFOCAL = ("sadness", "fear", "disgust", "surprise")  # merged as "other emotion" in Figure 1
# The four focal contrasts (Results; Supplementary Figures 2 and 3), as (emotion, a, b) for a − b.
FOCAL_CONTRASTS = (
    ("anger", "x", "instagram"),
    ("anger", "bluesky", "instagram"),
    ("happiness", "instagram", "x"),
    ("happiness", "instagram", "bluesky"),
)
# Safeguard on the denominator of every share: the corrected number of emotional posts is kept
# between 1/CLIP_FACTOR and CLIP_FACTOR times the classifier's expected number. Equation 1 in
# Methods 2.4 notes that it never binds in these data; it does not even in the smallest subsamples
# of Supplementary Figure 1. Every matched-topic label correction uses it.
CLIP_FACTOR = 3
# Each classifier fold scored the five topics it was not trained on (Supplementary Table 6c).
HELD_OUT_TOPICS = {
    1: ("Big Beautiful Bill", "Charlie Kirk", "Elon Musk", "MAGA", "US-Iran Strikes"),
    2: ("Inauguration 2025", "Kamala Harris", "Kilmar Abrego Garcia", "No Kings Protests", "Tariff"),
    3: ("Congress", "LA Wildfire", "Luigi Mangione", "TikTok Ban", "US Election 2024"),
    4: ("DOGE", "Donald Trump", "Immigration Raids", "MAHA", "Zohran Mamdani"),
}


def load_posts(labels: Path) -> pd.DataFrame:
    """The de-identified matched-topic posts, one row per post, in row-number order."""
    posts = pd.read_csv(Path(labels) / "matched_topic/posts.csv.gz", float_precision="round_trip")
    posts = posts.sort_values("row_number", ignore_index=True)
    if not np.array_equal(posts.row_number, np.arange(1, len(posts) + 1)):
        raise ValueError("Expected one row per anonymous row number, starting at one")
    if posts.topic.isna().any():
        raise ValueError("Every post needs a topic")
    probabilities = posts[[f"p_{e}" for e in EMOTIONS]].to_numpy()
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1)
    ):
        raise ValueError("Each post needs seven valid classifier probabilities")
    if not set(posts.platform) <= set(PLATFORMS):
        raise ValueError("Unexpected platform")
    if not posts.judge_label.dropna().isin(EMOTIONS).all() or not posts.is_quote.dropna().isin([0, 1]).all():
        raise ValueError("Unexpected judge label or quote flag")
    # Cross-fitting (Methods 2.3): every post was scored by the fold that held out its topic.
    fold_of = {topic: fold for fold, topics in HELD_OUT_TOPICS.items() for topic in topics}
    if not posts.topic.map(fold_of).eq(posts.fold).all():
        raise ValueError("Each post must be scored by the classifier fold that held out its topic")
    return posts


def mean_ci(values):
    """Mean across topics with a t-based 95% confidence interval."""
    values = np.asarray(values)
    mean = values.mean()
    margin = stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    return dict(estimate=mean, ci_lo=mean - margin, ci_hi=mean + margin, topics=len(values))


def paired_test(differences):
    """Paired comparison across topics: mean difference, t-test, exact Wilcoxon test and Cohen's dz."""
    values = np.asarray(differences)
    summary = mean_ci(values)
    se = stats.sem(values)
    return dict(
        **summary,
        t=summary["estimate"] / se,
        p=stats.ttest_1samp(values, 0).pvalue,
        p_wilcoxon=stats.wilcoxon(values, method="exact").pvalue,
        cohen_dz=summary["estimate"] / values.std(ddof=1),
        topics_positive=int((values > 0).sum()),
    )


def holm(p):
    """Holm step-down adjusted p-values, returned in the original order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted
