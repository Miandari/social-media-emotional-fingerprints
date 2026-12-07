"""The training calculation used to fit the released classifier weights (scikit-learn 1.7.2).

This file documents how weights/matched_topic.npz and weights/matched_user.npz were fitted. It cannot be
run from this repository: it needs the judge-labelled training posts and their text-embedding-3-large
embeddings, which are restricted and not included here. reproduce.py does not run it, and nothing in
the analyses depends on it (they start from the saved classifier probabilities in the labels). It also
needs scikit-learn==1.7.2, which neither requirements.txt lists, since the training cannot run here.

Each construct is a LogisticRegression(max_iter=1000) with scikit-learn's defaults otherwise, fitted
once per held-out fold on the training posts of every other fold (cross-fitting, Methods 2.3):

- matched_topic: four folds of five topics (Supplementary Table 6c), 24,114 training posts. The emotion
  classifier was trained on the judge's seven classes, in the order of predict.EMOTIONS["matched_topic"],
  and collapsed to four after scoring (note to Supplementary Table 6c).
- matched_user: two folds of accounts (Supplementary Table 6b), 24,518 training posts. The emotion
  classifier was trained on four classes, the judge's seven collapsed before training (note to
  Supplementary Table 6b): sadness, fear, disgust and surprise become other_emotion. Self-presentation,
  reactivity and political relevance are yes/no classifiers with one logit, for present. The judge rated
  self-presentation and reactivity 0, 1 or 2, and the paper counts 1 and 2 as present (Supplementary
  Note 3.1; Methods 2.2); political relevance is binary.

Every construct reads the embedding alone, except matched_user reactivity, which reads the embedding
followed by is_quote (see reactivity_features).

Reproducing the released weights exactly takes four further details, which are what the original fits
used: the stored float32 embeddings as features (as returned by the embedding service, without further
normalization), the judge's emotion labels as numeric codes (1 happiness, 2 sadness, 3 anger, 4 fear,
5 disgust, 6 surprise, 7 neutral, as in ../prompts/emotion.txt; for matched_user, codes 2, 4, 5 and 6
merged into one other-emotion code), the training posts in their original order, and two numerical
threads (OPENBLAS_NUM_THREADS=2, VECLIB_MAXIMUM_THREADS=2, OMP_NUM_THREADS=2). With these, refitting the
matched-topic folds reproduces the released coefficients exactly.

text-embedding-3-large returns vectors of unit length, so the unit-length normalization in predict.py
reproduces the training features up to float32 rounding and matters only for embeddings from other sources.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


def reactivity_features(embeddings, is_quote):
    """The 3,072 embedding values followed by the quote-tweet indicator (0 or 1)."""
    # The original fits also carried a reply indicator, 0 for every training post (replies were not in
    # the training sample). Its fitted coefficient was exactly zero, so it is left out here and in the
    # released weights.
    return np.column_stack([embeddings, np.asarray(is_quote, dtype=np.float32)])


def fit_folds(features, labels, folds, class_order):
    """Fit one construct once per fold, each time excluding that fold's training posts.

    features: one row per training post; labels: the judge's (collapsed) label for each post;
    folds: each post's fold; class_order: the class order to store (binary: negative, then positive).
    Returns coefficients (fold x class x feature) and intercepts (fold x class), folds in sorted order.
    """
    coefficients, intercepts = [], []
    for fold in np.unique(folds):
        train = folds != fold
        model = LogisticRegression(max_iter=1000).fit(features[train], labels[train])
        if set(model.classes_) != set(class_order):
            raise ValueError(f"Missing training class in fold {fold}")
        if len(class_order) == 2:
            # scikit-learn stores a single logit for the second (positive) class.
            if list(model.classes_) != list(class_order):
                raise ValueError("Binary labels must be ordered negative, positive")
            order = [0]
        else:
            order = [list(model.classes_).index(label) for label in class_order]
        coefficients.append(model.coef_[order])
        intercepts.append(model.intercept_[order])
    return np.stack(coefficients), np.stack(intercepts)
