# Judge and classifier

Reproduces **Supplementary Table 6a–b** (the judge against itself, and the cohort classifier against the judge), the agreement figures quoted in Methods 2.2–2.3, and the cohort counts in **Methods 1.2** ("Final cohort"). Supplementary Table 6c, for the matched-topic classifier, is in [`../../matched_topic/classifier_agreement`](../../matched_topic/classifier_agreement).

Table 6a: the judge (GPT-4.1) labelled 1,500 randomly drawn cohort posts twice more, on 7 September 2026, under the original settings, and each pair of runs is compared on the seven emotion classes and on the four classes of the analysis (sadness, fear, disgust and surprise merged), with 95% Wilson intervals (Methods 2.2). Table 6b compares the classifier's most probable label with the judge's label for each construct (Methods 2.3) on all judge-labelled posts, on held-out posts that no classifier was trained on, and on the training posts, each scored by the classifier of the other fold. The first two are weighted to the sample design: within each account and platform, a post counts as the cell's posts divided by its posts in the sample being scored. Agreement is the share of posts on which the labels match, κ is Cohen's kappa, and the majority-class rate is the agreement from always answering the most common judge label.

| File | Contents |
| --- | --- |
| `data/cohort_counts.csv` | Per `platform`: `accounts`, `posts`, posts per account (`min_posts`, quartiles `q1`, `median`, `q3`, `max_posts`), `accounts_at_cap` (accounts with 200 posts, the cap) and `judge_labels` (posts in the judge-labelled sample). |
| `data/table_s6b_classifier_agreement.csv` | Supplementary Table 6b: `construct` (`emotion`, `self_presentation`, `reactivity`, `political_relevance`), `scored_on` (`all_labelled_posts`, `held_out_posts`, `training_posts_scored_by_other_fold`), `posts` (unweighted count), `agreement_pct` (%), `kappa` and `majority_class_pct` (%). |
| `data/judge_retest_counts.csv` | For each pair of runs (`first`, `second`: `stored` is the original label, `run_a` and `run_b` the re-runs) and number of `classes` (4 or 7): the `posts` compared and the `agreements`. |
| `output/table_s6a_judge_retest.csv` | Supplementary Table 6a: the columns above plus `agreement_pct` and its 95% Wilson interval `ci_lo`, `ci_hi` (%). |

`from_labels.py` counts the posts in `classifier_predictions.csv` and `judge_labels.csv`, compares the classifier and judge labels using the `in_training` flag of `post_design.csv.gz`, and counts the matching labels in `judge_retest.csv` (all in `labels/matched_user/`). It stops if `judge_retest.csv` holds a blank or a code outside 1–7.
