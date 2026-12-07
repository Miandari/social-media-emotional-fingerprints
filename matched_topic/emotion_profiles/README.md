# Emotion profiles of X, Bluesky and Instagram

Reproduces **Figure 1**, **Supplementary Table 1** (non-focal emotions), **Supplementary Table 5** (posts per topic and platform), the label-noise share in **Supplementary Note 7.1** and the all-post contrasts in **Supplementary Note 7.3**, with the numbers in the Results section "Anger dominated political discourse on X and Bluesky but not on Instagram".

For each topic on each platform, `analysis.py` corrects the classifier's count of posts in each emotion with the judge's labels on that topic's labelled sample (Methods 2.4, equation 1). It then divides each corrected count by the corrected number of emotional posts. A platform's profile is the mean of these shares over the 20 topics, with a t-based 95% interval. Platforms are compared with paired t-tests across topics, alongside exact Wilcoxon tests and Cohen's dz (Methods 3.1–3.2). Holm adjustment applies within three families: the nine contrasts of anger, happiness and other emotions, the three of the share of emotional posts, and the twelve of the four non-focal emotions.

Shares are percentages and contrasts are percentage points (pp). Platform columns hold `x`, `bluesky` or `instagram`. A contrast is `platform_a` minus `platform_b`.

| File | Contents |
| --- | --- |
| `data/emotion_totals.csv` | One row per topic and platform (60 rows). `posts`: posts in the cell (N). `judge_sample`: posts with a judge label (m). `classifier_<e>_sum`: sum of the classifier's probabilities for emotion `<e>` over all N posts. `judge_minus_classifier_<e>_sum`: sum over the m labelled posts of the judge's label (1 or 0) minus that probability. `<e>` covers the six emotions and `emotional` (1 minus the neutral probability, and any judge label other than neutral). `label_variance_anger` and `label_variance_happiness`: the sampling variance of the corrected anger (happiness) share among emotional posts (Supplementary Note 7.1), as a squared fraction. |
| `output/fig1_emotion_profiles.pdf` | Figure 1. |
| `output/fig1_platform_profiles.csv` | Figure 1 bars. `measure` is `anger`, `happiness` or `other_emotion` (% of emotional posts), or `emotional` (% of all posts). `estimate` is the mean over topics, with `ci_lo` and `ci_hi`, over `topics` topics. |
| `output/fig1_platform_contrasts.csv` | The platform contrasts in the Results: `estimate` (pp), `ci_lo`, `ci_hi`, `t`, unadjusted `p`, exact `p_wilcoxon`, `cohen_dz`, `topics_positive` (topics with a positive difference) and `p_holm`. Happiness among emotional posts is Instagram minus X and Instagram minus Bluesky; the X–Bluesky happiness contrast is X minus Bluesky. |
| `output/topic_shares.csv` | The per-topic shares (%) behind every test. Six emotions and `other_emotion` (sadness + fear + disgust + surprise) are shares of emotional posts. `emotional`, `anger_of_all_posts` and `happiness_of_all_posts` are shares of all posts. |
| `output/table_s1_nonfocal_emotions.csv` | Supplementary Table 1. Rows with an empty `platform_b` are platform means for `platform_a`. The other rows are contrasts. Rows for the four emotions are Holm-adjusted within their twelve contrasts. The `other_emotion` contrast rows keep the adjustment of the family of nine. |
| `output/table_s5_posts_per_topic.csv` | Supplementary Table 5: posts per topic and platform, with row and column totals. |
| `output/note7_1_label_noise.csv` | Supplementary Note 7.1, for each focal contrast. `sampling_variance_pp2`: mean over topics of the labelling-noise variance of the difference (pp²). `topic_variance_pp2`: variance of the difference across topics (pp²). `label_noise_pct`: the first as a percentage of the second. |
| `output/note7_3_all_post_contrasts.csv` | Supplementary Note 7.3: contrasts of anger and happiness as shares of all posts (pp), unadjusted. Unlike Figure 1, happiness keeps the order X − Instagram, Bluesky − Instagram and X − Bluesky. |

`from_labels.py` builds `data/emotion_totals.csv` from `labels/matched_topic/posts.csv.gz` (see `../README.md`). For each topic and platform, it sums the classifier probabilities over all posts and the judge-minus-classifier residuals over the labelled posts.
