# Anger in quote-posts and other posts on the same topic

Reproduces **Supplementary Note 2**, which the Results cite: on X and on Bluesky, quote-posts were angrier than other posts about the same topic.

This is a post-hoc analysis (Methods 3.2, "Quote-posts"). Quote status comes from platform metadata, which records it on X and Bluesky but not on Instagram. Posts whose quote status is not recorded are left out. The comparison includes replies, which the matched-topic corpus does not set apart (the labels carry no reply flag), so `other` means every post that is not a quote-post. Within each topic on each platform, the label correction (Methods 2.4) is applied separately to quote-posts and to other posts. Both groups use the weight of their topic and platform: posts with a recorded status over the labelled posts among them. `analysis.py` takes anger as a percentage of emotional posts in each group. It then compares the two groups with a paired t-test across the 20 topics, alongside an exact Wilcoxon test.

| File | Contents |
| --- | --- |
| `data/quote_post_totals.csv` | One row per platform (`x`, `bluesky`), topic and `post_type` (`quote` or `other`). `posts`: posts in the group. `corrected_emotional` and `corrected_anger`: corrected numbers of emotional and angry posts. |
| `output/note2_quote_posts.csv` | One row per platform. `known_posts`: posts with a recorded quote status. `quote_posts`: how many of them are quote-posts. `quote_anger_pct` and `other_anger_pct`: anger as % of emotional posts, mean over topics. `estimate`: quote minus other (pp), with `ci_lo`, `ci_hi`, `t`, `p`, `p_wilcoxon`, `cohen_dz` and `topics_positive` (topics in which quote-posts were angrier). |

`from_labels.py` builds `data/quote_post_totals.csv` from `labels/matched_topic/posts.csv.gz` (see `../README.md`). It uses the `is_quote` flag, the judge's labels and the anger and neutral probabilities.
