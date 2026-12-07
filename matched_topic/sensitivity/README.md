# Sensitivity to the posts and topics sampled

Reproduces **Supplementary Figures 1–3** and the numbers in their legends (Methods 3.2, "Sensitivity analyses").

- **Figure S1 (posts per topic).** Each topic's posts on each platform are cut to a random 100, 200, …, 2,000 posts, or all of them if the topic has fewer. This is repeated 200 times at each size. Each cut keeps 10% of its posts labelled and is corrected against those labels as in the full analysis. In each repetition the shares are then averaged over the 20 topics. `from_labels.py` does the resampling; `analysis.py` plots it.
- **Figure S2 (subsets of topics).** For each size from 1 to 20, `analysis.py` draws 1,000 random subsets of topics (one at size 20) and averages each platform's shares over each subset (panels b–d). Independently, it draws 1,000 further subsets of each size for each focal contrast and runs a paired t-test across each subset's topics (panel a).
- **Figure S3 (leave one topic out).** Each focal contrast is recomputed without each topic in turn.

Figures S2 and S3 start from the per-topic shares in `../emotion_profiles/data/emotion_totals.csv`, computed as for Figure 1. The focal contrasts are anger on X and on Bluesky minus Instagram, and happiness on Instagram minus X and minus Bluesky. Shares are % of emotional posts and contrasts are pp.

| File | Contents |
| --- | --- |
| `data/post_subsampling.csv` | One row per `posts_per_cell` (posts per topic and platform), `platform` and `emotion` (`anger`, `happiness`). `mean`: mean over the repetitions of the topic-averaged share. `lo` and `hi`: 2.5th and 97.5th percentiles over the repetitions. `reps`: number of repetitions (200). |
| `output/figS1_posts_per_topic.pdf` | Supplementary Figure 1. |
| `output/figS1_values.csv` | `data/post_subsampling.csv` plus `full_sample`, the Figure 1 value (dashed lines). |
| `output/figS2_topic_subsets.pdf` | Supplementary Figure 2. |
| `output/figS2_profiles.csv` | Panels b–d, by subset size `topics`, `emotion` and `platform`. `mean`: mean share over subsets. `lo` and `hi`: central 95% of subsets. `full_sample`: the all-topic value. |
| `output/figS2_contrasts.csv` | Panel a, by `topics` and focal contrast (`emotion`, `platform_a`, `platform_b`). `in_direction`: fraction of subsets with a positive mean difference. `significant_in_direction`: the share of subsets whose mean difference is in the predicted direction and whose paired t-test gives p < 0.05 (blank where fewer than three topics). |
| `output/figS3_leave_one_out.pdf` | Supplementary Figure 3. |
| `output/figS3_values.csv` | One row per focal contrast and `left_out` topic. `full_sample`, `full_sample_ci_lo` and `full_sample_ci_hi`: the all-topic contrast and its 95% interval. The remaining columns are the paired test across the other 19 topics: `estimate`, `ci_lo`, `ci_hi`, `topics`, `t`, `p`, `p_wilcoxon`, `cohen_dz`, `topics_positive`. |

`from_labels.py` builds `data/post_subsampling.csv` from `labels/matched_topic/posts.csv.gz` (see `../README.md`). It uses one random stream, `np.random.default_rng(20260914)`, consumed topic by topic and platform by platform. The topic subsets in `analysis.py` use the seeds `[20260914, 5]` (shares) and `[20260914, 55]` (contrasts, drawn one contrast after another).
