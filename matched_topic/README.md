# Matched-topic analysis

Do X, Bluesky and Instagram differ in emotional tone when the topic is held constant? This dataset holds the code and aggregate data for the matched-topic analysis (Methods 1.1 and 3.2; Results, "Anger dominated political discourse on X and Bluesky but not on Instagram").

## The corpus

The corpus has 241,127 public posts about 20 political topics: 86,165 from X, 92,408 from Bluesky and 62,554 from Instagram, published between 1 October 2024 and 30 September 2025. The topics are Big Beautiful Bill, Charlie Kirk, Congress, DOGE, Donald Trump, Elon Musk, Immigration Raids, Inauguration 2025, Kamala Harris, Kilmar Abrego Garcia, LA Wildfire, Luigi Mangione, MAGA, MAHA, No Kings Protests, Tariff, TikTok Ban, US Election 2024, US-Iran Strikes and Zohran Mamdani. Every topic appears on all three platforms, with 2,151 to 7,397 posts per topic and platform (Supplementary Table 5). Unlike the matched-user cohort, the corpus keeps replies; the labels carry no reply flag.

`search_terms.csv` is **Supplementary Table 4**, the terms used to collect the posts. `x_and_bluesky` holds the plain-text queries, separated by semicolons, and `instagram` the hashtags.

The judge (GPT-4.1) labelled each post in a random sample of about 10% of each topic's posts on each platform, 24,114 posts in all. It used seven classes: happiness, sadness, anger, fear, disgust, surprise and neutral. A classifier trained on these labels gave every post a probability for each class. The judge's labels then correct the classifier's counts within each topic on each platform (Methods 2.3–2.4). Every cross-platform test treats the topic as the unit of analysis, so the 20 topics weigh equally whatever their number of posts.

## Analyses

| Folder | Paper items |
| --- | --- |
| [`emotion_profiles/`](emotion_profiles/README.md) | Figure 1; Supplementary Tables 1 and 5; Supplementary Notes 7.1 (label noise) and 7.3 (all posts as the base) |
| [`quote_posts/`](quote_posts/README.md) | Supplementary Note 2 (quote-posts on X and Bluesky) |
| [`sensitivity/`](sensitivity/README.md) | Supplementary Figures 1–3 (posts per topic, subsets of topics, leaving out one topic) |
| [`classifier_agreement/`](classifier_agreement/README.md) | Supplementary Table 6c (classifier against the judge) |

`common.py` holds the definitions and tests that the folders share: the platforms, the seven emotions, the four focal contrasts, the classifier folds, the topic-level t-intervals and paired tests, and the Holm adjustment. `figure_style.py` holds the figure style. From the repository root, `python reproduce.py matched_topic/emotion_profiles` (or any list of folders) renders each folder's `output/` from its `data/`.

## De-identified labels

Every file in the `data/` folders was built by that folder's `from_labels.py` from one file of de-identified labels, `labels/matched_topic/posts.csv.gz`. That file is not part of this repository, because the ethics approval covers the release of aggregate statistics and code only. It is documented here so that each `from_labels.py` can be checked against its input. Given the labels, `python reproduce.py matched_topic/emotion_profiles matched_topic/quote_posts matched_topic/sensitivity matched_topic/classifier_agreement --labels labels` rebuilds these `data/` folders in `rebuilt/`, renders the figures and tables there and compares every file with the released one. `labels/SHA256SUMS` lists the checksums it expects.

The file has one row per post (241,127 rows) and no post text, author or date.

| Column | Contents |
| --- | --- |
| `row_number` | Anonymous key, 1 to 241,127. The code processes posts in this order, which fixes the random streams. |
| `topic` | The post's topic, one of the 20 in `search_terms.csv`. |
| `platform` | `x`, `bluesky` or `instagram`. |
| `fold` | The classifier fold, 1 to 4, that scored the post: the fold that held out the post's topic (`HELD_OUT_TOPICS` in `common.py`; Supplementary Table 6c). Each fold's classifier was trained on the judge-labelled posts of the other three folds' topics, so no post was scored by a classifier trained on a post from its own topic. |
| `is_quote` | 1 for a quote-post, 0 for any other post (replies included), and empty where the platform metadata does not record quote status: every Instagram post, 3,536 X posts and 2,559 Bluesky posts. |
| `judge_label` | The judge's emotion label for the 24,114 posts in the labelled sample (`happiness`, `sadness`, `anger`, `fear`, `disgust`, `surprise` or `neutral`). Empty for all other posts. |
| `p_happiness`, `p_sadness`, `p_anger`, `p_fear`, `p_disgust`, `p_surprise`, `p_neutral` | The classifier's probabilities for the seven classes. They sum to one for each post. |
