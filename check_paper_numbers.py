"""Check the numbers printed in the paper against the tables in this repository.

    python reproduce.py            # refresh every output/ folder
    python check_paper_numbers.py

Each entry gives a place in the paper, the numbers as printed there, and the repository
values they come from. A number matches when the repository value, rounded half up to the
printed precision, equals the printed number. P-values printed in scientific notation are
compared at two significant digits. Statements such as "all p >= 0.15" are checked as stated.
"""

import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOPIC = "matched_topic"
USER = "matched_user"

# Files, by the analysis that writes them
EMOTION_TOTALS = f"{TOPIC}/emotion_profiles/data/emotion_totals.csv"
PROFILES = f"{TOPIC}/emotion_profiles/output/fig1_platform_profiles.csv"
CONTRASTS = f"{TOPIC}/emotion_profiles/output/fig1_platform_contrasts.csv"
NONFOCAL = f"{TOPIC}/emotion_profiles/output/table_s1_nonfocal_emotions.csv"
POSTS_PER_TOPIC = f"{TOPIC}/emotion_profiles/output/table_s5_posts_per_topic.csv"
LABEL_NOISE = f"{TOPIC}/emotion_profiles/output/note7_1_label_noise.csv"
ALL_POST_CONTRASTS = f"{TOPIC}/emotion_profiles/output/note7_3_all_post_contrasts.csv"
QUOTE_POSTS = f"{TOPIC}/quote_posts/output/note2_quote_posts.csv"
TOPIC_AGREEMENT = f"{TOPIC}/classifier_agreement/data/table_s6c_classifier_agreement.csv"
FIG_S1 = f"{TOPIC}/sensitivity/output/figS1_values.csv"
FIG_S2 = f"{TOPIC}/sensitivity/output/figS2_contrasts.csv"
FIG_S3 = f"{TOPIC}/sensitivity/output/figS3_values.csv"
PLATFORM = f"{USER}/platform_differences/data/platform_estimates.csv"
SIGN_TESTS = f"{USER}/platform_differences/data/sign_tests.csv"
ODDS_RATIOS = f"{USER}/platform_differences/data/odds_ratios.csv"
CORRELATIONS = f"{USER}/behaviour_associations/output/fig3_fig4_correlations.csv"
QUOTE_CONTRAST = f"{USER}/behaviour_associations/data/quote_tweet_contrast.csv"
DIRECTED = f"{USER}/behaviour_associations/data/directed_quote_tweets.csv"
DECOMPOSITION = f"{USER}/gap_decomposition/output/table_s2_gap_decomposition.csv"
CHECKS = f"{USER}/gap_decomposition/data/note4_checks.csv"
GAP_VARIATION = f"{USER}/gap_decomposition/output/note4_4_gap_variation.csv"
DIVERGENCE = f"{USER}/gap_decomposition/data/table_s3_divergence.csv"
SPANS = f"{USER}/common_months/data/note1_posting_spans.csv"
COMMON_MONTHS = f"{USER}/common_months/data/note1_common_month_gaps.csv"
REPLIES = f"{USER}/replies/data/note5_decomposition.csv"
POST_TYPES = f"{USER}/replies/data/note5_post_type_contrasts.csv"
NOISE = f"{USER}/sensitivity/data/post_sampling_noise.csv"
BY_POSTS = f"{USER}/sensitivity/data/decomposition_by_posts.csv"
BY_ACCOUNTS = f"{USER}/sensitivity/data/decomposition_by_accounts.csv"
POSTS_PER_ACCOUNT = f"{USER}/sensitivity/data/posts_per_account.csv"
SUBSETS = f"{USER}/sensitivity/data/account_subsets.csv"
SUBSET_GAPS = f"{USER}/sensitivity/data/account_subset_gaps.csv"
RETEST = f"{USER}/judge_and_classifier/output/table_s6a_judge_retest.csv"
COHORT_AGREEMENT = f"{USER}/judge_and_classifier/data/table_s6b_classifier_agreement.csv"
COHORT_COUNTS = f"{USER}/judge_and_classifier/data/cohort_counts.csv"
ACCOUNTS = f"{USER}/label_correction/data/table_s7_accounts_by_analysis.csv"
DENOMINATOR_BOUND = f"{USER}/label_correction/data/denominator_bound.csv"

failures = []
count = 0


@cache
def table(path):
    return pd.read_csv(ROOT / path)


def row(path, **where):
    """The one row of a table matching every column=value pair (None matches a blank cell)."""
    frame = table(path)
    keep = np.ones(len(frame), bool)
    for column, value in where.items():
        keep &= frame[column].isna() if value is None else frame[column].astype(str).eq(str(value))
    if keep.sum() != 1:
        raise LookupError(f"{path}: {keep.sum()} rows match {where}")
    return frame[keep].iloc[0]


def ci(r, sign=1):
    """Estimate and interval of a row; sign=-1 gives magnitudes printed for negative values."""
    low, high = sorted([sign * r.ci_lo, sign * r.ci_hi])
    return sign * r.estimate, low, high


def rounded(value, places):
    return Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def check(where, printed, *values):
    """printed: the numbers as printed, e.g. "53.4 [47.5, 59.4]", matched in order to values."""
    global count
    numbers = re.findall(r"-?\d+(?:\.\d+)?", printed.replace(",", " "))
    if len(numbers) != len(values):
        raise ValueError(f"{where}: {len(numbers)} printed numbers, {len(values)} values")
    for number, value in zip(numbers, values):
        count += 1
        places = len(number.split(".")[1]) if "." in number else 0
        if rounded(value, places) != Decimal(number):
            failures.append(f"{where}: printed {number}, repository {rounded(value, places)} ({value:.6g})")


def check_p(where, printed, value):
    """A p-value printed as m x 10^e, written here as "1.3e-6"."""
    global count
    count += 1
    if Decimal(f"{value:.1e}") != Decimal(printed):
        failures.append(f"{where}: printed {printed}, repository {value:.2g}")


def holds(where, statement, condition, detail=""):
    global count
    count += 1
    if not condition:
        failures.append(f"{where}: '{statement}' does not hold {detail}".rstrip())


def matched_topic():
    # Results, first section, and Figure 1
    for platform, anger, happiness in [
        ("x", "53.4 [47.5, 59.4]", "26.3 [21.9, 30.7]"),
        ("bluesky", "61.1 [53.6, 68.6]", "15.2 [10.8, 19.6]"),
        ("instagram", "31.8 [24.6, 39.0]", "50.9 [43.6, 58.1]"),
    ]:
        check(f"Results, anger on {platform}", anger, *ci(row(PROFILES, measure="anger", platform=platform)))
        check(
            f"Results, happiness on {platform}",
            happiness,
            *ci(row(PROFILES, measure="happiness", platform=platform)),
        )
    for (measure, a, b), (printed, t, p, dz) in {
        ("anger", "x", "instagram"): ("21.6 [15.9, 27.3]", "7.92", "1.4e-6", "1.77"),
        ("anger", "bluesky", "instagram"): ("29.3 [22.5, 36.1]", "9.03", "2.1e-7", "2.02"),
        ("happiness", "instagram", "x"): ("24.6 [17.8, 31.4]", "7.55", "2.4e-6", "1.69"),
        ("happiness", "instagram", "bluesky"): ("35.7 [29.5, 41.9]", "12.07", "2.1e-9", "2.70"),
    }.items():
        r = row(CONTRASTS, measure=measure, platform_a=a, platform_b=b)
        where = f"Results, {measure} {a} - {b}"
        check(where, printed, *ci(r))
        check(where + ", t(19) and Cohen's dz", f"{t} {dz}", r.t, r.cohen_dz)
        check_p(where + ", Holm-adjusted p", p, r.p_holm)
        check_p(where + ", Wilcoxon p", "1.9e-6", r.p_wilcoxon)
        holds(where, "every one of the 20 topics in the same direction", r.topics_positive == 20)
    r = row(CONTRASTS, measure="anger", platform_a="x", platform_b="bluesky")
    check("Results, anger 7.7 pp higher on Bluesky, p = 0.16", "7.7 0.16", -r.estimate, r.p_holm)
    r = row(CONTRASTS, measure="happiness", platform_a="x", platform_b="bluesky")
    check(
        "Results, happiness 11.1 pp lower on Bluesky, p = 0.004", "11.1 [5.3, 16.9] 0.004", *ci(r), r.p_holm
    )
    contrasts = table(CONTRASTS)
    holds(
        "Results, other emotions",
        "all p >= 0.15",
        contrasts[contrasts.measure == "other_emotion"].p_holm.min() >= 0.145,
    )
    emotional = contrasts[contrasts.measure == "emotional"]
    holds("Results, emotional posts", "all p >= 0.26", emotional.p_holm.min() >= 0.255)
    shares = table(PROFILES).query("measure == 'emotional'").estimate
    check("Results, share of emotional posts 78.9% to 80.6%", "78.9 80.6", shares.min(), shares.max())

    # Methods 1.1 and Supplementary Table 5
    counts = table(POSTS_PER_TOPIC).set_index("topic")
    total = counts.loc["All topics"]
    check(
        "Methods 1.1, posts",
        "241127 86165 92408 62554",
        total.all_platforms,
        total.x,
        total.bluesky,
        total.instagram,
    )
    topics = counts.drop("All topics")
    cells = topics[["x", "bluesky", "instagram"]].to_numpy()
    check(
        "Methods 1.1 and Table S5, posts per topic",
        "9147 16188 11902.5",
        topics.all_platforms.min(),
        topics.all_platforms.max(),
        topics.all_platforms.median(),
    )
    check(
        "Methods 1.1 and Table S5, posts per topic and platform",
        "2151 7397 4431.5",
        cells.min(),
        cells.max(),
        np.median(cells),
    )

    for topic, printed in {
        "Big Beautiful Bill": "4405 4495 4378 13278",
        "Charlie Kirk": "2647 7397 2636 12680",
        "Congress": "4453 4485 2955 11893",
        "DOGE": "4495 4496 2182 11173",
        "Donald Trump": "5639 4390 6159 16188",
        "Elon Musk": "4137 4315 4947 13399",
        "Immigration Raids": "4136 3882 2474 10492",
        "Inauguration 2025": "4444 4475 2701 11620",
        "Kamala Harris": "4702 4552 2658 11912",
        "Kilmar Abrego Garcia": "2308 4494 2345 9147",
        "LA Wildfire": "5123 5022 3088 13233",
        "Luigi Mangione": "3676 4091 2554 10321",
        "MAGA": "4419 4490 2776 11685",
        "MAHA": "4494 4499 2305 11298",
        "No Kings Protests": "4451 4368 2593 11412",
        "Tariff": "4445 4493 4463 13401",
        "TikTok Ban": "4135 4490 3670 12295",
        "US Election 2024": "5067 4984 2282 12333",
        "US-Iran Strikes": "4498 4496 2151 11145",
        "Zohran Mamdani": "4491 4494 3237 12222",
    }.items():
        r = counts.loc[topic]
        check(f"Table S5, {topic}", printed, r.x, r.bluesky, r.instagram, r.all_platforms)

    # Methods 2.1: each non-focal emotion is at most 11% of emotional posts on any platform
    nonfocal = table(NONFOCAL)
    platform_means = nonfocal[nonfocal.platform_b.isna() & (nonfocal.measure != "other_emotion")].estimate
    holds("Methods 2.1", "each non-focal emotion at most 11% on any platform", platform_means.max() < 11.05)

    # Methods 2.3 and 2.4
    pooled = row(TOPIC_AGREEMENT, fold="pooled")
    check("Methods 2.3, matched-topic agreement and kappa", "75.6 0.65", pooled.agreement_pct, pooled.kappa)
    check("Methods 2.4, judge-labelled matched-topic posts", "24114", pooled.training_labels)
    totals = table(EMOTION_TOTALS)
    expected = totals.classifier_emotional_sum
    corrected = expected + totals.posts / totals.judge_sample * totals.judge_minus_classifier_emotional_sum
    holds(
        "Methods 2.4",
        "the denominator bound never binds in the matched-topic corpus",
        ((corrected > expected / 3) & (corrected < 3 * expected)).all(),
    )

    # Supplementary Note 2
    for platform, printed, t, topics_positive in [
        ("x", "8.6 [5.2, 12.0]", "5.27", 18),
        ("bluesky", "6.3 [2.9, 9.7]", "3.86", 16),
    ]:
        r = row(QUOTE_POSTS, platform=platform)
        check(f"Note 2, quote-posts angrier on {platform}", printed, *ci(r))
        check(f"Note 2, t(19) on {platform}", t, r.t)
        holds(
            f"Note 2, {platform}",
            f"angrier in {topics_positive} of 20 topics",
            r.topics_positive == topics_positive,
        )
    holds("Note 2, X", "p < 0.001", row(QUOTE_POSTS, platform="x").p < 0.001)
    check("Note 2, Bluesky p", "0.001", row(QUOTE_POSTS, platform="bluesky").p)

    # Supplementary Note 7.1 and 7.3
    noise = table(LABEL_NOISE).label_noise_pct
    check(
        "Note 7.1, label sampling noise 3 to 5% of the across-topic variance", "3 5", noise.min(), noise.max()
    )
    for (measure, a, b), printed in {
        ("anger_of_all_posts", "x", "instagram"): "17.0 [11.8, 22.2]",
        ("anger_of_all_posts", "bluesky", "instagram"): "24.5 [17.0, 32.0]",
        ("happiness_of_all_posts", "x", "instagram"): "-20.1 [-26.6, -13.6]",
        ("happiness_of_all_posts", "bluesky", "instagram"): "-28.8 [-34.3, -23.3]",
    }.items():
        r = row(ALL_POST_CONTRASTS, measure=measure, platform_a=a, platform_b=b)
        check(f"Note 7.3, {measure} {a} - {b}", printed, *ci(r))
        holds(f"Note 7.3, {measure} {a} - {b}", "p < 1e-5", r.p < 1e-5)

    # Supplementary Table 1
    table_s1 = {
        "sadness": [
            "3.8 [0.6, 7.0]",
            "4.2 [2.3, 6.1]",
            "5.7 [0.9, 10.6]",
            "-1.9 [-3.8, -0.1] 0.34",
            "-1.5 [-5.6, 2.6] 1",
            "-0.4 [-3.0, 2.2] 1",
        ],
        "fear": [
            "7.6 [4.8, 10.3]",
            "11.0 [7.0, 15.0]",
            "5.6 [3.1, 8.0]",
            "2.0 [0.1, 4.0] 0.34",
            "5.5 [2.5, 8.4] 0.011",
            "-3.5 [-5.6, -1.3] 0.035",
        ],
        "disgust": [
            "1.6 [1.2, 2.1]",
            "2.0 [1.4, 2.7]",
            "0.8 [0.5, 1.2]",
            "0.8 [0.4, 1.2] 0.006",
            "1.2 [0.6, 1.7] 0.003",
            "-0.4 [-1.2, 0.4] 1",
        ],
        "surprise": [
            "7.3 [5.5, 9.1]",
            "6.4 [4.7, 8.2]",
            "5.2 [2.8, 7.5]",
            "2.2 [-0.1, 4.5] 0.38",
            "1.3 [-1.5, 4.0] 1",
            "0.9 [-0.4, 2.2] 0.84",
        ],
        "other_emotion": [
            "20.3 [15.4, 25.2]",
            "23.7 [17.7, 29.7]",
            "17.3 [11.5, 23.1]",
            "3.0 [-0.7, 6.8] 0.19",
            "6.4 [0.3, 12.5] 0.16",
            "-3.4 [-7.4, 0.6] 0.19",
        ],
    }
    for measure, printed in table_s1.items():
        for platform, text in zip(["x", "bluesky", "instagram"], printed[:3]):
            check(
                f"Table S1, {measure} on {platform}",
                text,
                *ci(row(NONFOCAL, measure=measure, platform_a=platform, platform_b=None)),
            )
        for (a, b), text in zip(
            [("x", "instagram"), ("bluesky", "instagram"), ("x", "bluesky")], printed[3:]
        ):
            r = row(NONFOCAL, measure=measure, platform_a=a, platform_b=b)
            check(f"Table S1, {measure} {a} - {b}", text, *ci(r), r.p_holm)

    # Supplementary Table 6c
    for fold, (training, posts, printed) in {
        "1": (17893, 6221, "74.5 0.62 44.5 73.9"),
        "2": (18357, 5757, "76.4 0.66 42.5 76.0"),
        "3": (18094, 6020, "75.3 0.67 29.1 73.9"),
        "4": (17998, 6116, "76.0 0.64 44.9 75.6"),
        "pooled": (24114, 24114, "75.6 0.65 40.3 74.8"),
    }.items():
        r = row(TOPIC_AGREEMENT, fold=fold)
        check(
            f"Table S6c, fold {fold} training labels and posts scored",
            f"{training} {posts}",
            r.training_labels,
            r.posts,
        )
        check(
            f"Table S6c, fold {fold}",
            printed,
            r.agreement_pct,
            r.kappa,
            r.majority_class_pct,
            r.agreement_7class_pct,
        )

    # Supplementary Figures 1-3
    s1 = table(FIG_S1)
    holds(
        "Fig. S1",
        "200 cuts at each size from 100 to 2,000 posts",
        (s1.reps == 200).all() and sorted(s1.posts_per_cell.unique()) == list(range(100, 2001, 100)),
    )
    spread = (
        np.maximum((s1.lo - s1.full_sample).abs(), (s1.hi - s1.full_sample).abs())
        .groupby(s1.posts_per_cell)
        .max()
    )
    holds(
        "Fig. S1",
        "within 3 pp from 500 posts (not at 400)",
        spread[spread.index >= 500].max() < 3 and spread[400] >= 3,
    )
    holds(
        "Fig. S1",
        "within 2 pp from 800 posts (not at 700)",
        spread[spread.index >= 800].max() < 2 and spread[700] >= 2,
    )
    s2 = table(FIG_S2)
    lowest = s2.groupby("topics").significant_in_direction.min()
    check(
        "Fig. S2, lowest share significant at 3, 4, 5 and 6 topics",
        "32.4 68.3 93.0 99.4",
        *(100 * lowest[[3, 4, 5, 6]]),
    )
    holds("Fig. S2", "100% at every size from 7 topics", (lowest[lowest.index >= 7] == 1).all())
    # "Throughout": at every size where some subsets miss p < 0.05 (at larger sizes all contrasts
    # tie at 100%).
    unsettled = lowest[lowest < 1].index
    weakest = s2[
        (s2.emotion == "happiness") & (s2.platform_a == "instagram") & (s2.platform_b == "x")
    ].set_index("topics")
    holds(
        "Fig. S2",
        "weakest contrast throughout is happiness, Instagram - X",
        (weakest.significant_in_direction[unsettled] == lowest[unsettled]).all(),
    )
    holds(
        "Fig. S2",
        "every subset placed every contrast in the predicted direction",
        (s2.in_direction == 1).all(),
    )
    s3 = table(FIG_S3)
    check("Fig. S3, largest move of a contrast", "1.6", (s3.estimate - s3.full_sample).abs().max())
    holds("Fig. S3", "every contrast significant in every set (p < 1e-5)", (s3.p < 1e-5).all())


def matched_user():
    # Results: the same users on X and Instagram (Figure 2)
    def platform(measure, scope, printed, sign=1):
        check(f"{measure}, {scope}", printed, *ci(row(PLATFORM, measure=measure, scope=scope), sign))

    platform("anger", "x", "45.9 [44.1, 47.7]")
    platform("anger", "instagram", "34.6 [32.7, 36.5]")
    platform("anger", "x_minus_instagram", "11.3 [9.9, 12.7]")
    platform("happiness", "x", "38.3 [36.5, 40.2]")
    platform("happiness", "instagram", "51.3 [49.2, 53.3]")
    platform("happiness", "x_minus_instagram", "12.9 [11.5, 14.5]", sign=-1)
    for emotion in ("anger", "happiness"):
        r = row(PLATFORM, measure=emotion, scope="x_minus_instagram")
        holds(f"Results, {emotion} gap", "p < 0.001, bootstrap", r.p_boot < 0.001)
        for scope in ("x", "instagram"):
            nonpolitical = row(PLATFORM, measure=f"{emotion}_nonpolitical", scope=scope).estimate
            overall = row(PLATFORM, measure=emotion, scope=scope).estimate
            direction = nonpolitical < overall if emotion == "anger" else nonpolitical > overall
            holds(
                f"Results, non-political posts on {scope}", f"less angry and happier ({emotion})", direction
            )
    for emotion, printed in [("anger", "1.60 [1.51, 1.70]"), ("happiness", "0.59 [0.55, 0.63]")]:
        r = row(ODDS_RATIOS, emotion=emotion)
        check(f"Results, odds ratio for {emotion}", printed, r.odds_ratio, r.ci_lo, r.ci_hi)
    for measure, printed in [
        ("anger", "76.9 [73.4, 80.2]"),
        ("happiness", "74.6 [71.3, 78.1]"),
        ("reactivity", "75.9 [72.4, 79.2]"),
        ("nonquote_reactivity", "67.4 [63.6, 71.3]"),
        ("self_presentation", "76.6 [73.3, 79.9]"),
    ]:
        r = row(SIGN_TESTS, measure=measure)
        check(
            f"Results, accounts with more {measure} on {r.higher_on}", printed, r.share_pct, r.ci_lo, r.ci_hi
        )
        holds(f"Results, sign test for {measure}", "p < 0.001", r.p < 0.001)
    platform("anger_political", "x_minus_instagram", "10.7 [9.2, 12.3]")
    platform("happiness_political", "x_minus_instagram", "11.4 [9.7, 13.0]", sign=-1)
    platform("anger_nonpolitical", "x_minus_instagram", "8.4 [6.5, 10.4]")
    platform("happiness_nonpolitical", "x_minus_instagram", "13.1 [11.0, 15.4]", sign=-1)
    platform("other_emotion", "x_minus_instagram", "1.6 [0.8, 2.5]")
    platform("emotional", "x_minus_instagram", "1.2 [0.2, 2.2]", sign=-1)
    check(
        "Results, emotional posts p",
        "0.016",
        row(PLATFORM, measure="emotional", scope="x_minus_instagram").p_boot,
    )
    check(
        "Results, emotional posts on X and Instagram",
        "81.5 82.7",
        row(PLATFORM, measure="emotional", scope="x").estimate,
        row(PLATFORM, measure="emotional", scope="instagram").estimate,
    )

    # Results: behaviours
    platform("reactivity", "x", "34.5 [32.9, 36.2]")
    platform("reactivity", "instagram", "20.2 [19.1, 21.4]")
    platform("reactivity", "x_minus_instagram", "14.3 [12.8, 16.0]")
    platform("quote_tweeting", "x", "23.7 [22.0, 25.4]")
    platform("nonquote_reactivity", "x", "13.4 [12.6, 14.2]")
    platform("nonquote_reactivity", "instagram", "20.2 [19.1, 21.4]")
    platform("nonquote_reactivity", "x_minus_instagram", "-6.81 [-8.02, -5.62]")
    platform("self_presentation", "x", "34.9 [33.3, 36.4]")
    platform("self_presentation", "instagram", "49.2 [47.2, 51.1]")
    platform("self_presentation", "x_minus_instagram", "-14.3 [-15.9, -12.7]")
    check(
        "Results, quote-tweets also directed at their target (%)", "89", table(DIRECTED).directed_share_pct[0]
    )

    # Results: correlations (Figures 3 and 4)
    def correlation(behaviour, emotion, scope, series, printed, p=None):
        r = row(CORRELATIONS, behaviour=behaviour, emotion=emotion, scope=scope, series=series)
        where = f"Results, r for {behaviour} and {emotion}, {scope}, {series}"
        check(where, printed, *ci(r))
        if p == "<=0.022":
            holds(where, "p <= 0.022", r.p_holm <= 0.022)
        elif p is not None:
            check(where + ", Holm-adjusted p", p, r.p_holm)

    correlation("reactivity", "anger", "instagram", "all", "-0.22 [-0.30, -0.14]", "<=0.022")
    correlation("reactivity", "happiness", "instagram", "all", "0.27 [0.19, 0.34]", "<=0.022")
    correlation("reactivity", "anger", "x", "all", "0.10 [0.01, 0.19]", "0.15")
    correlation("reactivity", "happiness", "x", "all", "-0.06 [-0.15, 0.02]", "0.25")
    correlation("reactivity", "anger", "x_minus_instagram", "all", "0.14 [0.05, 0.24]", "0.065")
    correlation("reactivity", "happiness", "x_minus_instagram", "all", "-0.10 [-0.20, 0.01]", "0.20")
    correlation("reactivity", "happiness", "x", "no_quote_tweets", "0.20 [0.10, 0.29]", "<=0.022")
    correlation(
        "reactivity", "happiness", "x_minus_instagram", "no_quote_tweets", "0.21 [0.10, 0.31]", "<=0.022"
    )
    correlation("reactivity", "anger", "x", "no_quote_tweets", "-0.14 [-0.23, -0.05]", "0.065")
    correlation("reactivity", "anger", "x_minus_instagram", "no_quote_tweets", "-0.11 [-0.21, -0.01]", "0.17")
    quote = "quote_tweeting_of_all_posts"
    correlation(quote, "anger", "x", "all", "0.19 [0.11, 0.26]")
    correlation(quote, "anger", "x_minus_instagram", "all", "0.27 [0.18, 0.36]")
    correlation(quote, "happiness", "x", "all", "-0.19 [-0.26, -0.12]")
    correlation(quote, "happiness", "x_minus_instagram", "all", "-0.29 [-0.38, -0.20]")
    correlations = table(CORRELATIONS)
    holds(
        "Results, quote-tweet correlations",
        "all four p < 0.001",
        correlations[correlations.behaviour == quote].p_boot.max() < 0.001,
    )
    correlation("self_presentation", "anger", "x", "all", "-0.39 [-0.47, -0.31]")
    correlation("self_presentation", "anger", "instagram", "all", "-0.42 [-0.49, -0.35]")
    correlation("self_presentation", "happiness", "x", "all", "0.50 [0.42, 0.58]")
    correlation("self_presentation", "happiness", "instagram", "all", "0.52 [0.45, 0.59]")
    correlation("self_presentation", "anger", "x_minus_instagram", "all", "-0.48 [-0.57, -0.39]")
    correlation("self_presentation", "happiness", "x_minus_instagram", "all", "0.63 [0.55, 0.71]")
    presentation = correlations[correlations.behaviour == "self_presentation"]
    holds(
        "Results, Figure 4",
        "all 22 associations significant (p <= 0.022)",
        len(presentation) == 22 and (presentation.p_holm <= 0.022).all(),
    )
    check("Methods 3.4, smallest Holm-adjusted value in a family of 22", "0.022", presentation.p_holm.min())
    holds("Methods 3.4", "the correlations use 601 accounts", (correlations.accounts == 601).all())
    for emotion, printed in [("anger", "4.6 [2.4, 7.0]"), ("happiness", "4.1 [2.1, 6.2]")]:
        r = row(QUOTE_CONTRAST, emotion=emotion)
        check(
            f"Results, quote-tweets against other posts, {emotion}",
            printed,
            *ci(r, sign=1 if emotion == "anger" else -1),
        )
        holds(f"Results, quote-tweets against other posts, {emotion}", "p < 0.001", r.p_boot < 0.001)
        holds("Methods 3.4", "553 accounts in the quote-tweet contrast", r.accounts == 553)

    # Results: the gap decomposition (Figure 5) and Supplementary Table 2
    def term(emotion, quantity, printed):
        check(
            f"Table S2, {emotion} {quantity}",
            printed,
            *ci(row(DECOMPOSITION, emotion=emotion, quantity=quantity)),
        )

    for emotion, terms in {
        "anger": {
            "nonquote_reactivity": "-0.02 [-0.77, 0.75]",
            "slope_nonquote_reactivity": "0.004 [-0.112, 0.109]",
            "quote_tweeting": "3.0 [1.3, 4.7]",
            "slope_quote_tweeting": "0.125 [0.054, 0.200]",
            "self_presentation": "4.9 [3.6, 6.4]",
            "slope_self_presentation": "-0.345 [-0.429, -0.261]",
            "residual": "3.4 [1.5, 5.3]",
            "total_contribution": "7.9 [6.1, 9.7]",
            "percent_explained": "69.6 [54.3, 86.3]",
            "gap": "11.3 [9.9, 12.7]",
            "r_squared_pct": "25.4 [17.8, 35.0]",
        },
        "happiness": {
            "nonquote_reactivity": "-0.36 [-1.10, 0.38]",
            "slope_nonquote_reactivity": "0.054 [-0.055, 0.165]",
            "quote_tweeting": "-2.5 [-4.3, -0.8]",
            "slope_quote_tweeting": "-0.107 [-0.180, -0.035]",
            "self_presentation": "-7.7 [-9.4, -6.1]",
            "slope_self_presentation": "0.535 [0.446, 0.628]",
            "residual": "-2.4 [-4.3, -0.6]",
            "total_contribution": "-10.6 [-12.5, -8.7]",
            "percent_explained": "81.7 [67.9, 95.4]",
            "gap": "-12.9 [-14.5, -11.5]",
            "r_squared_pct": "41.8 [32.9, 51.9]",
        },
    }.items():
        for quantity, printed in terms.items():
            term(emotion, quantity, printed)
    term("both", "mean_shift_nonquote_reactivity", "-6.81 [-8.02, -5.62]")
    term("both", "mean_shift_quote_tweeting", "23.7 [22.0, 25.4]")
    term("both", "mean_shift_self_presentation", "-14.3 [-15.9, -12.7]")
    shared = table(DECOMPOSITION).query("emotion == 'both'").set_index("quantity").estimate
    check(
        "Results, largest |r| between regressors",
        "0.35",
        shared[shared.index.str.startswith("r_")].abs().max(),
    )
    vif = shared[shared.index.str.startswith("vif_")]
    check("Results, variance inflation factors", "1.13 1.19", vif.min(), vif.max())
    term("both", "gap_correlation", "-0.86 [-0.90, -0.82]")

    # Methods 1.2 and 2.4: the cohort
    x, ig = row(COHORT_COUNTS, platform="x"), row(COHORT_COUNTS, platform="instagram")
    check("Methods 1.2, posts on X and Instagram", "108734 72177", x.posts, ig.posts)
    check(
        "Methods 1.2, X: median, quartiles, accounts at cap, fewest posts",
        "200 177 200 320 17",
        x["median"],
        x.q1,
        x.q3,
        x.accounts_at_cap,
        x.min_posts,
    )
    check(
        "Methods 1.2, Instagram: median, quartiles, accounts at cap, fewest posts",
        "121 65 187 129 10",
        ig["median"],
        ig.q1,
        ig.q3,
        ig.accounts_at_cap,
        ig.min_posts,
    )
    labels = x.judge_labels + ig.judge_labels
    check(
        "Methods 2.4, judge-labelled cohort posts and share",
        "46894 25.9",
        labels,
        100 * labels / (x.posts + ig.posts),
    )

    # Methods 2.2 and 2.3, Supplementary Table 6a-b
    for (first, second, classes), printed in {
        ("stored", "run_a", 4): "82.5 [80.5, 84.4]",
        ("stored", "run_a", 7): "81.9 [79.9, 83.8]",
        ("stored", "run_b", 4): "83.1 [81.1, 84.9]",
        ("stored", "run_b", 7): "82.1 [80.0, 83.9]",
        ("run_a", "run_b", 4): "86.9 [85.1, 88.5]",
        ("run_a", "run_b", 7): "86.1 [84.2, 87.7]",
    }.items():
        r = row(RETEST, first=first, second=second, classes=classes)
        check(
            f"Table S6a, {first} against {second}, {classes} classes",
            printed,
            r.agreement_pct,
            r.ci_lo,
            r.ci_hi,
        )
    for construct, printed in {
        "emotion": ["78.7 0.69 35.6", "78.0 0.68 35.1", "78.3 0.69 35.4"],
        "political_relevance": ["88.9 0.74 67.7", "88.4 0.73 67.7", "88.7 0.74 67.7"],
        "self_presentation": ["86.1 0.70 62.3", "85.7 0.69 62.8", "86.0 0.69 62.5"],
        "reactivity": ["86.3 0.61 73.6", "86.2 0.61 73.3", "86.3 0.61 73.5"],
    }.items():
        for scored_on, posts, text in zip(
            ["held_out_posts", "training_posts_scored_by_other_fold", "all_labelled_posts"],
            [28797, 18097, 46894],
            printed,
        ):
            r = row(COHORT_AGREEMENT, construct=construct, scored_on=scored_on)
            check(
                f"Table S6b, {construct}, {scored_on}",
                f"{posts} {text}",
                r.posts,
                r.agreement_pct,
                r.kappa,
                r.majority_class_pct,
            )
    held_out = table(COHORT_AGREEMENT).query("scored_on == 'held_out_posts' and construct != 'emotion'")
    check(
        "Methods 2.3, other constructs: agreement 86 to 89%, kappa 0.61 to 0.74",
        "86 89 0.61 0.74",
        held_out.agreement_pct.min(),
        held_out.agreement_pct.max(),
        held_out.kappa.min(),
        held_out.kappa.max(),
    )
    # Methods 2.4: cells in which the bound on the corrected denominator binds
    bound = table(DENOMINATOR_BOUND).set_index("measure")
    emotional_posts = bound.loc[["anger", "happiness", "other_emotion"]]
    check(
        "Methods 2.4, bound binds for the shares of emotional posts",
        "9 1204",
        emotional_posts.cells_bound.iloc[0],
        emotional_posts.cells.iloc[0],
    )
    holds(
        "Methods 2.4",
        "the same count for anger, happiness and other emotion",
        emotional_posts.nunique().eq(1).all(),
    )
    check(
        "Methods 2.4, bound binds for the shares of non-political emotional posts",
        "46 1203",
        bound.loc["anger_nonpolitical", "cells_bound"],
        bound.loc["anger_nonpolitical", "cells"],
    )
    holds(
        "Methods 2.4",
        "the bound binds in at most 4% of cells for any subset",
        (bound.cells_bound / bound.cells).max() <= 0.04,
    )
    reactive = row(COHORT_AGREEMENT, construct="reactivity", scored_on="held_out_posts")
    check(
        "Table S6b note, reactive posts are the minority class (%)", "26", 100 - reactive.majority_class_pct
    )

    # Supplementary Table 3 and Methods 3.5
    for emotion, bands in {
        "anger": [
            "4.2 [1.2, 7.0]",
            "6.5 [4.0, 9.1]",
            "9.9 [7.6, 12.0]",
            "15.0 [11.8, 18.5]",
            "20.8 [17.2, 24.2]",
            "11.3 [9.9, 12.7]",
        ],
        "happiness": [
            "-4.8 [-7.1, -2.7]",
            "-5.9 [-8.6, -3.4]",
            "-10.7 [-13.0, -8.3]",
            "-16.4 [-20.1, -13.0]",
            "-27.1 [-31.2, -22.8]",
            "-12.9 [-14.5, -11.5]",
        ],
    }.items():
        for band, printed in zip(["under_20", "20_to_40", "40_to_60", "60_to_80", "over_80", "all"], bands):
            check(
                f"Table S3, {emotion} gap, divergence {band}",
                printed,
                *ci(row(DIVERGENCE, emotion=emotion, quantity="gap", divergence_band=band)),
            )
    check(
        "Table S3, Spearman rho, anger",
        "0.34 [0.26, 0.41]",
        *ci(row(DIVERGENCE, emotion="anger", quantity="spearman_rho")),
    )
    check(
        "Table S3, Spearman rho, happiness",
        "-0.39 [-0.46, -0.31]",
        *ci(row(DIVERGENCE, emotion="happiness", quantity="spearman_rho")),
    )
    bands = (
        table(DIVERGENCE)
        .query("emotion == 'anger' and quantity == 'gap'")
        .set_index("divergence_band")
        .accounts
    )
    for emotion in ("anger", "happiness"):
        gaps = (
            table(DIVERGENCE)
            .query("emotion == @emotion and quantity == 'gap' and divergence_band != 'all'")
            .set_index("divergence_band")
            .estimate[["under_20", "20_to_40", "40_to_60", "60_to_80", "over_80"]]
        )
        holds(
            "Results",
            f"the {emotion} gap widened with behavioural divergence",
            gaps.abs().is_monotonic_increasing,
        )
    check(
        "Methods 3.5, accounts per divergence band",
        "83 138 160 106 115 602",
        *bands[["under_20", "20_to_40", "40_to_60", "60_to_80", "over_80", "all"]],
    )

    # Supplementary Table 7
    accounts = table(ACCOUNTS).set_index("analysis").accounts
    check(
        "Table S7, accounts entering each analysis",
        "602 602 601 601 601 553",
        *accounts[
            [
                "platform_contrasts_and_gap_decomposition",
                "political_estimates",
                "nonpolitical_estimates",
                "correlations",
                "quote_tweets_removed_series",
                "within_account_quote_tweet_contrast",
            ]
        ],
    )

    # Supplementary Note 1
    full, common = row(SPANS, sample="full"), row(SPANS, sample="common_month")
    check(
        "Note 1, all posts: median span on X and Instagram (days)",
        "93 286",
        full.median_span_x_days,
        full.median_span_instagram_days,
    )
    check(
        "Note 1, all posts: offset median and quartiles (days)",
        "29 -67 107",
        full.median_offset_days,
        full.offset_q1_days,
        full.offset_q3_days,
    )
    check("Note 1, all posts: offsets over 90 days (%)", "51", full.over_90_days_pct)
    check("Note 1, common months: accounts", "498", common.accounts)
    check(
        "Note 1, common months: offset median and quartiles (days)",
        "8 -2 23",
        common.median_offset_days,
        common.offset_q1_days,
        common.offset_q3_days,
    )
    check(
        "Note 1, common months: median span on X and Instagram (days)",
        "98 113",
        common.median_span_x_days,
        common.median_span_instagram_days,
    )

    def months(comparison, measure, subset, printed, sign=1):
        r = row(COMMON_MONTHS, comparison=comparison, measure=measure, subset=subset)
        check(f"Note 1, {comparison} {measure} {subset}", printed, *ci(r, sign))
        return r

    r = months("common_months", "anger", "all", "11.0 [9.4, 12.5]")
    check("Note 1, accounts with 10 or more posts per platform in common months", "423", r.accounts)
    months("common_months", "happiness", "all", "12.2 [10.5, 13.8]", sign=-1)
    months("change_from_full", "anger", "all", "-0.3 [-1.1, 0.5]")
    months("change_from_full", "happiness", "all", "1.2 [0.4, 2.0]")
    months("common_months", "anger", "political", "9.8 [7.9, 11.6]")
    months("common_months", "happiness", "political", "10.3 [8.3, 12.2]", sign=-1)
    months("common_months", "anger", "nonpolitical", "8.5 [6.1, 11.0]")
    months("common_months", "happiness", "nonpolitical", "11.7 [8.8, 14.9]", sign=-1)
    months("change_from_full", "emotional", "all", "0.0 [-0.6, 0.7]")
    changes = table(COMMON_MONTHS).query(
        "comparison == 'change_from_full' and measure != 'emotional' and subset != 'all'"
    )
    holds(
        "Note 1",
        "subset gaps changed by at most 1.5 pp, every interval including zero",
        changes.estimate.abs().max() < 1.55 and ((changes.ci_lo < 0) & (changes.ci_hi > 0)).all(),
    )

    # Supplementary Note 4
    for emotion, observed, null in [("anger", "7.87", "0.00 0.84"), ("happiness", "-10.57", "-0.02 0.95")]:
        r = row(CHECKS, check="permutation", emotion=emotion)
        check(f"Note 4.1, observed contribution, {emotion}", observed, r.total_contribution)
        check(
            f"Note 4.1, permuted mean and s.d., {emotion}",
            null,
            r.null_total_contribution_mean,
            r.null_total_contribution_sd,
        )
        holds(f"Note 4.1, {emotion}", "p < 0.001", r.p_total_contribution < 0.001)
    for emotion, printed in [
        ("anger", "3.43 3.28 [1.21, 5.22]"),
        ("happiness", "-2.37 -2.32 [-4.54, -0.39]"),
    ]:
        r = row(CHECKS, check="split_half", emotion=emotion)
        check(
            f"Note 4.2, in-sample and held-out residual, {emotion}",
            printed,
            r.residual,
            r.heldout_residual_median,
            r.heldout_residual_lo,
            r.heldout_residual_hi,
        )
    noise = table(NOISE)

    def noise_value(kind, posts, quantity, emotion=None):
        rows = noise[(noise.kind == kind) & (noise.posts_per_account == posts) & (noise.quantity == quantity)]
        if emotion is not None:
            rows = rows[rows.emotion == emotion]
        return rows.value.item()

    for behaviour, printed in [
        ("self_presentation", "0.59 0.88"),
        ("quote_tweeting", "0.82 0.97"),
        ("nonquote_reactivity", "0.47 0.80"),
    ]:
        check(
            f"Note 4.3, reliability of {behaviour} at 20 and 200 posts",
            printed,
            noise_value("regressor", 20, f"reliability_{behaviour}"),
            noise_value("regressor", 200, f"reliability_{behaviour}"),
        )
    by_posts = table(BY_POSTS)
    for (emotion, quantity), printed in {
        ("anger", "self_presentation"): "4.94 4.8 4.3 5.22 5.7",
        ("anger", "quote_tweeting"): "2.95 3.0 2.8 2.89 -2.1",
        ("anger", "residual"): "3.43 3.8 4.2 3.20 -6.6",
        ("happiness", "self_presentation"): "-7.67 -6.0 -6.2 -8.29 8.1",
        ("happiness", "quote_tweeting"): "-2.54 -3.0 -2.7 -2.36 -7.3",
        ("happiness", "residual"): "-2.37 -3.5 -3.7 -1.96 -17.3",
    }.items():
        full_value = noise_value("full_sample", 200, quantity, emotion)
        removed = noise_value("full_size_sampling_noise_removed", 200, quantity, emotion)
        observed = by_posts[
            (by_posts.posts_per_account == 20)
            & (by_posts.emotion == emotion)
            & (by_posts.quantity == quantity)
        ]["mean"].item()
        check(
            f"Note 4.3, {emotion} {quantity}: Fig. 5, observed and predicted at 20 posts, "
            "noise removed, change %",
            printed,
            full_value,
            observed,
            noise_value("predicted_from_post_sampling_noise", 20, quantity, emotion),
            removed,
            100 * (removed / full_value - 1),
        )
    variation = table(GAP_VARIATION).iloc[0]
    check("Note 4.4, raw correlation of the gaps", "-0.82", variation.raw_gap_correlation)
    check(
        "Note 4.4, s.d. of the other-emotion, anger and happiness gaps",
        "9.1 15.7 18.1",
        variation.other_emotion_sd_pp,
        variation.anger_sd_pp,
        variation.happiness_sd_pp,
    )

    # Supplementary Note 5
    def replies(comparison, emotion, quantity):
        return row(REPLIES, comparison=comparison, emotion=emotion, quantity=quantity)

    for emotion, terms in {
        "anger": {
            "gap": "10.99 [9.64, 12.34]",
            "percent_explained": "70.8 [50.7, 90.4]",
            "self_presentation": "5.16 [3.93, 6.55]",
            "quote_tweeting": "2.40 [0.80, 4.13]",
            "nonquote_reactivity": "0.22 [-0.69, 1.10]",
        },
        "happiness": {
            "gap": "-12.03 [-13.54, -10.58]",
            "percent_explained": "79.5 [62.0, 97.1]",
            "self_presentation": "-7.56 [-9.19, -6.11]",
            "quote_tweeting": "-2.42 [-4.08, -0.84]",
            "nonquote_reactivity": "0.42 [-0.48, 1.37]",
        },
    }.items():
        for quantity, printed in terms.items():
            check(
                f"Note 5, with replies, {emotion} {quantity}",
                printed,
                *ci(replies("with_replies", emotion, quantity)),
            )
    check(
        "Note 5, gaps without replies",
        "11.30 -12.94",
        replies("without_replies", "anger", "gap").estimate,
        replies("without_replies", "happiness", "gap").estimate,
    )
    check(
        "Note 5, percent explained without replies",
        "69.6 81.7",
        replies("without_replies", "anger", "percent_explained").estimate,
        replies("without_replies", "happiness", "percent_explained").estimate,
    )
    reply = row(POST_TYPES, emotion="anger", post_type="reply")
    check(
        "Note 5, replies added and accounts with replies", "50472 572", reply.posts, reply.accounts_with_posts
    )
    for emotion, post_type, printed in [
        ("anger", "reply_minus_quote_tweet", "-4.27 [-6.39, -2.06]"),
        ("happiness", "reply_minus_quote_tweet", "5.98 [3.75, 8.24]"),
        ("anger", "reply_minus_other", "-0.46 [-2.19, 1.57]"),
        ("happiness", "reply_minus_other", "2.30 [0.41, 4.12]"),
    ]:
        check(
            f"Note 5, {emotion} {post_type}",
            printed,
            *ci(row(POST_TYPES, emotion=emotion, post_type=post_type)),
        )

    # Supplementary Note 7.3
    platform("anger_of_all_posts", "x_minus_instagram", "9.2 [8.0, 10.4]")
    platform("happiness_of_all_posts", "x_minus_instagram", "-11.6 [-12.8, -10.3]")
    narrower = 0
    for emotion in ("anger", "happiness"):
        all_posts = row(PLATFORM, measure=f"{emotion}_of_all_posts", scope="x_minus_instagram")
        emotional = row(PLATFORM, measure=emotion, scope="x_minus_instagram")
        holds("Note 7.3, matched users", f"{emotion}: p < 0.001", all_posts.p_boot < 0.001)
        holds(
            "Note 7.3",
            f"{emotion} gap kept its sign",
            np.sign(all_posts.estimate) == np.sign(emotional.estimate),
        )
        narrower += (all_posts.ci_hi - all_posts.ci_lo) < (emotional.ci_hi - emotional.ci_lo)
    for emotion, platforms in [
        ("anger", ("x", "instagram")),
        ("anger", ("bluesky", "instagram")),
        ("happiness", ("x", "instagram")),
        ("happiness", ("bluesky", "instagram")),
    ]:
        all_posts = row(
            ALL_POST_CONTRASTS,
            measure=f"{emotion}_of_all_posts",
            platform_a=platforms[0],
            platform_b=platforms[1],
        )
        frame = table(CONTRASTS)
        emotional = frame[
            (frame.measure == emotion) & frame.platform_a.isin(platforms) & frame.platform_b.isin(platforms)
        ].iloc[0]
        holds(
            "Note 7.3",
            f"{emotion} {platforms} kept its sign",
            np.sign(all_posts.estimate)
            == np.sign(emotional.estimate) * (1 if emotional.platform_a == platforms[0] else -1),
        )
        narrower += (all_posts.ci_hi - all_posts.ci_lo) < (emotional.ci_hi - emotional.ci_lo)
    check("Note 7.3, intervals narrower on the all-post base (of six)", "5", narrower)

    # Supplementary Figures 4-7
    def spread(path, size):
        frame = table(path)
        return (
            np.maximum((frame.lo - frame.full_sample).abs(), (frame.hi - frame.full_sample).abs())
            .groupby(frame[size])
            .max()
        )

    s4 = spread(POSTS_PER_ACCOUNT, "posts_per_account")
    posts_design = table(POSTS_PER_ACCOUNT)
    holds(
        "Fig. S4",
        "100 cuts at each size from 10 to 200 posts",
        (posts_design.reps == 100).all()
        and posts_design.posts_per_account.min() == 10
        and posts_design.posts_per_account.max() == 200,
    )
    accounts_design = table(SUBSETS)
    holds(
        "Fig. S5",
        "1,000 subsets at each size from 25 accounts (one at the full 602)",
        (accounts_design[accounts_design.accounts < 602].reps == 1000).all()
        and accounts_design.accounts.min() == 25,
    )
    holds("Fig. S4", "within 3 pp down to 10 posts", s4.max() < 3)
    holds("Fig. S4", "within 2 pp from 20 posts (not at 10)", s4[s4.index >= 20].max() < 2 and s4[10] >= 2)
    gaps = table(SUBSET_GAPS)
    smallest = gaps[gaps.accounts == 25].set_index("emotion")
    holds(
        "Fig. S5",
        "every subset but one placed both gaps on the side of the full cohort",
        round(1000 * (1 - smallest.in_direction.min())) == 1
        and (gaps[gaps.accounts > 25].in_direction == 1).all()
        and (smallest.in_direction.max() == 1),
    )
    holds(
        "Fig. S5",
        "both gaps significant in every subset of 75 or more accounts",
        (gaps[gaps.accounts >= 75].both_significant == 1).all(),
    )
    check(
        "Fig. S5, both gaps significant in 25-account subsets (%)",
        "88.1",
        100 * smallest.both_significant.iloc[0],
    )
    s5 = spread(SUBSETS, "accounts")
    holds(
        "Fig. S5",
        "profiles within 3 pp from 200 accounts (not at 150)",
        s5[s5.index >= 200].max() < 3 and s5[150] >= 3,
    )
    for emotion, printed in [
        ("anger", "4.8 4.9 4.3 3.0 3.0 2.8"),
        ("happiness", "-6.0 -7.7 -6.2 -3.0 -2.5 -2.7"),
    ]:
        at20 = by_posts[(by_posts.posts_per_account == 20) & (by_posts.emotion == emotion)].set_index(
            "quantity"
        )
        check(
            f"Fig. S6, {emotion}: self-presentation and quote-tweeting at 20 posts, full and predicted",
            printed,
            at20.loc["self_presentation", "mean"],
            noise_value("full_sample", 200, "self_presentation", emotion),
            noise_value("predicted_from_post_sampling_noise", 20, "self_presentation", emotion),
            at20.loc["quote_tweeting", "mean"],
            noise_value("full_sample", 200, "quote_tweeting", emotion),
            noise_value("predicted_from_post_sampling_noise", 20, "quote_tweeting", emotion),
        )
    s7 = table(BY_ACCOUNTS)
    s7 = s7[(s7.accounts >= 50) & s7.quantity.isin(["self_presentation", "quote_tweeting"])]
    check(
        "Fig. S7, largest distance of a mean contribution from the full cohort",
        "0.2",
        (s7["mean"] - s7.full_sample).abs().max(),
    )
    excludes = ((s7.lo > 0) | (s7.hi < 0)).groupby([s7.quantity, s7.accounts]).all()
    holds("Fig. S7", "self-presentation excludes zero from 50 accounts", excludes["self_presentation"].all())
    holds(
        "Fig. S7",
        "quote-tweeting excludes zero from 200 accounts (not at 150)",
        excludes["quote_tweeting"][excludes["quote_tweeting"].index >= 200].all()
        and not excludes["quote_tweeting"][150],
    )


def main():
    matched_topic()
    matched_user()
    if failures:
        print(f"{len(failures)} of {count} numbers differ from the paper:")
        print("\n".join("  " + f for f in failures))
        sys.exit(1)
    print(f"All {count} numbers checked match the paper.")


if __name__ == "__main__":
    main()
