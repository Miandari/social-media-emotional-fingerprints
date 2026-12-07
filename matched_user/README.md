# Matched-user analysis

The matched-user analysis compares the same accounts on X and on Instagram (Methods 1.2 and 3.3–3.5). The cohort is 602 single-individual accounts that post on both platforms. Each has at least 10,000 followers on each platform, has been active on both for at least a year with at least 10 posts on each in the collection window, and devoted more than 20% of its posts on each platform to political content. For each account we analysed up to 200 of its most recent posts on each platform from 1 October 2024 to 30 September 2025: 108,734 posts on X and 72,177 on Instagram (180,911 in all). Replies on X are excluded, because their Instagram counterparts could not be collected. Supplementary Note 5 adds them back. Quote-tweets are kept, and Instagram has none.

The judge (GPT-4.1) labelled a random sample of up to 40 posts per account and platform (46,894 posts) for emotion, reactivity, self-presentation and political relevance. It labelled emotion with the seven-class prompt (the six basic emotions and neutral; Supplementary Note 3.2), and the labels are released collapsed to four classes: anger, happiness, other emotion (sadness, fear, disgust or surprise) and neutral. The classifier scored every post (Methods 2.3). Each post was scored by a version trained only on the other half of the accounts. Every estimate starts from each account's label-corrected shares on each platform: the classifier's count in a category plus N/m times the judge-minus-classifier differences on the account's m labelled posts, divided by the corrected count of the share's base (Methods 2.4). The same labelled posts give each share's sampling covariance, used to disattenuate correlations and slopes (Supplementary Notes 7.1–7.2). Intervals and p-values come from 2,000 bootstrap resamples of the 602 accounts (Methods 3.1).

## Analyses

| Folder | Paper items | What it does |
| --- | --- | --- |
| [`label_correction`](label_correction) | Methods 2.4 and Supplementary Note 7.1 (the label correction), Supplementary Table 7 | `estimator.py`, the label correction used by every folder below; the mean correction terms behind Figure 2, with a worked example in its README; the accounts entering each analysis |
| [`platform_differences`](platform_differences) | Figure 2; platform means, gaps, odds ratios, sign tests and behaviour rates in the Results; Supplementary Note 7.3 (cohort gaps) | Mean shares on each platform and within-account gaps |
| [`behaviour_associations`](behaviour_associations) | Figures 3 and 4; the correlations, quote-tweet contrast and directed quote-tweets in the Results | Disattenuated correlations between behaviours and emotions |
| [`gap_decomposition`](gap_decomposition) | Figure 5, Supplementary Tables 2 and 3, Supplementary Notes 4.1, 4.2 and 4.4 | Splits the anger and happiness gaps into contributions of non-quote reactivity, self-presentation and quote-tweeting |
| [`common_months`](common_months) | Supplementary Note 1 | The gaps within the calendar months in which an account posted on both platforms |
| [`replies`](replies) | Supplementary Note 5 | The gaps and decomposition with X replies added; replies against quote-tweets and other posts |
| [`sensitivity`](sensitivity) | Supplementary Figures 4–7, Supplementary Note 4.3 | Profiles and decomposition with fewer posts per account and fewer accounts |
| [`judge_and_classifier`](judge_and_classifier) | Supplementary Table 6a–b, cohort counts in Methods 1.2 | The judge against itself, and the classifier against the judge |

Each folder's `data/` holds the released summary statistics. Where a folder has an `analysis.py`, its `output/` holds the figures and tables made from `data/` (`python reproduce.py matched_user/<folder>`). Its `from_labels.py` shows how `data/` was computed from the de-identified labels. Two modules here are shared by the folders: `common.py` (platform and scope names, the Figure 5 measures, the bootstrap p-value and interval, and the Holm adjustment) and `figure_style.py` (the figure style, colours and the drawing of the account point layers).

## De-identified labels

The ethics approval allows the release of aggregate statistics and code only, so the post-level labels are not in this repository. Researchers can request them from Mostafa Miandari Hossein (mostafa.miandari@gmail.com) under the conditions in the repository's README. With the labels in `labels/`, `python reproduce.py --labels labels` checks them against `labels/SHA256SUMS`, rebuilds every `data/` and `output/` folder under `rebuilt/` and compares each file with the released one. The folder `labels/matched_user/` holds the files below. Post text, dates, usernames and platform identifiers are not included. `row_number` is an anonymous key from 1 to 180,911 shared by the post files. `account_id` is an anonymous account key from `A0001` to `A0602`. In the `.npz` files, accounts are positions (from 0) in the sorted list `account_ids`.

**`classifier_predictions.csv`**: one row per post (180,911).

| Column | Contents |
| --- | --- |
| `row_number`, `account_id` | Anonymous keys. |
| `platform` | `x` or `instagram`. |
| `is_quote` | 1 if the platform metadata record the post as a quote-tweet, else 0 (always 0 on Instagram). |
| `p_happiness`, `p_anger`, `p_other_emotion`, `p_neutral` | The classifier's probabilities for the four emotion classes (they sum to 1). Another emotion is sadness, fear, disgust or surprise. |
| `p_reactivity`, `p_self_presentation`, `p_political` | The classifier's probabilities that the post is reactive, presents the self and is politically relevant. |
| `classifier_emotion_label` | The most probable emotion class (`anger`, `happiness`, `other_emotion`, `neutral`). |
| `classifier_reactivity_label`, `classifier_self_presentation_label`, `classifier_political_label` | 1 if the probability is 0.5 or more, else 0. The labels enter only the agreement in Supplementary Table 6b. The estimates use the probabilities. |

**`judge_labels.csv`**: one row per judge-labelled post (46,894; a random sample of up to 40 per account and platform).

| Column | Contents |
| --- | --- |
| `row_number` | Anonymous key. |
| `judge_emotion_label` | The judge's seven-class label, collapsed to four classes: `anger`, `happiness`, `other_emotion` (sadness, fear, disgust or surprise) or `neutral`. |
| `judge_reactivity_label`, `judge_self_presentation_label` | 1 if the judge rated the behaviour present or ambiguous, 0 if absent (Methods 2.2). |
| `judge_political_label` | 1 if politically relevant, else 0. |

**`post_design.csv.gz`**: one row per post.

| Column | Contents |
| --- | --- |
| `row_number` | Anonymous key. |
| `in_training` | 1 for the 18,097 posts of the analysed accounts that were among the classifier's 24,518 training posts (all of them in the judge-labelled sample; Supplementary Table 6b), else 0. |
| `in_common_month` | 1 if the account posted on both platforms in the post's calendar month (Supplementary Note 1). |

**`bootstrap_accounts.npz`**: `account_ids` (the 602 sorted account keys) and `resamples` (2,000 × 602): the account bootstrap, drawn with replacement. A resampled account brings its posts on both platforms.

**`resampling_draws.npz`**: `account_ids`, as above. `permutations` (2,000 × 602): the donor account whose behaviour gaps are paired with each account's emotion gaps (Supplementary Note 4.1). `split_halves` (2 × 200 × 301): for each emotion, 200 random halves of the accounts on which the slopes are fitted (Supplementary Note 4.2). `common_month_bootstrap` (2,000 × 602): the bootstrap for Supplementary Note 1. `account_subset_<n>` (1,000 × n, for n = 25, 50, 75, 100 and 150 to 550 in steps of 50): random subsets of n accounts without replacement (Supplementary Figures 5 and 7).

**`post_ranks.npy`**: 100 × 180,911 integers. Column j is the post with `row_number` j + 1. Row i gives the post's rank in the i-th random order among the posts of its account and platform with the same judge-sample status (labelled or not). Cutting an account to k posts keeps the lowest ranks, separately among labelled and unlabelled posts, so that the cut keeps the account's labelled fraction (Supplementary Figures 4 and 6, Supplementary Note 4.3).

**`posting_spans.csv`**: one row per account and sample, in an order that does not identify the account. `sample` is `full` (all posts of the 602 accounts) or `common_month` (the common-month posts of the 498 accounts that have any). `span_x_days` and `span_instagram_days` give the period covered by the account's posts on X and on Instagram, in days. `offset_days` is the median date of its X posts minus that of its Instagram posts, in days (positive when the X posts are more recent).

**`judge_retest.csv`**: one row per re-labelled post (1,500), without keys. `stored` is the judge's original seven-class emotion label (November 2025). `run_a` and `run_b` are two re-runs under the same settings on 7 September 2026. Codes follow the emotion prompt (Supplementary Note 3.2): 1 happiness, 2 sadness, 3 anger, 4 fear, 5 disgust, 6 surprise, 7 neutral.

**`x_with_replies.csv.gz`**: one row per X post of the cohort accounts with replies included (159,206: the 108,734 main X posts and the 50,472 in-window replies from 572 accounts; Supplementary Note 5). Unlike `judge_labels.csv`, it holds a judge emotion label for every main X post, not only for the 40-per-cell sample. Those labels on the posts outside the sample are used only for the post-type contrasts of Supplementary Note 5; every other estimate, including the decomposition with replies, uses the judge-labelled sample and the label correction for the main posts.

| Column | Contents |
| --- | --- |
| `account_id` | Anonymous key. |
| `row_number` | The main post's key in the files above; blank for replies. |
| `is_reply` | 1 for a reply, else 0. |
| `is_quote` | 1 if the post embeds a quoted post (a reply can), else 0. |
| `judge_emotion_label` | The judge's archived emotion label, collapsed to the same four classes, for every post, including every main X post and not only the judge-labelled sample (for the posts in that sample it is the label in `judge_labels.csv`). |
| `judge_reactivity_label`, `judge_self_presentation_label` | The judge's labels for replies (1 present or ambiguous, 0 absent); blank for the main posts. |
