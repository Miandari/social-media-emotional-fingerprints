# Agreement of the matched-topic classifier with the judge

Reproduces **Supplementary Table 6c** and the matched-topic agreement in Methods 2.3 (75.6%, κ = 0.65).

The matched-topic classifier was trained on the judge's labels for 24,114 posts, about 10% of each topic's posts on each platform. The 20 topics were split into four folds of five, and each fold's posts were scored by a version of the classifier trained on the other three folds (Methods 2.3). This table compares each post's most probable class with the judge's label on the labelled posts, by fold and pooled. The classifier predicts seven classes. They are merged into four (anger, happiness, other emotion, neutral) for the main agreement, κ and majority-class rate. The seven-class agreement is given for reference. The classifier's predicted labels are used directly, without the label correction.

The table needs post-level labels, so it is released as a final table in `data/` and there is no `analysis.py`.

| File | Contents |
| --- | --- |
| `data/table_s6c_classifier_agreement.csv` | One row per `fold` (1–4) and a `pooled` row. `held_out_topics`: the five topics the fold's classifier was not trained on. `training_labels`: judge-labelled posts the fold's classifier was trained on (the labelled posts of the other three folds' topics; all labelled posts for pooled). `posts`: judge-labelled posts the fold scored. `agreement_pct`: four-class agreement (%). `kappa`: Cohen's κ. `majority_class_pct`: agreement from always answering the most common judge class (%). `agreement_7class_pct`: seven-class agreement (%). |

`from_labels.py` builds the table from `labels/matched_topic/posts.csv.gz` (see `../README.md`). Posts are grouped by their recorded `fold`, the classifier that scored them.
