# Classifiers for new posts

The paper labels every post with classifiers: logistic regressions trained to reproduce the labels of the judge, GPT-4.1 (Methods 2.2–2.3). This folder holds their fitted weights so that new posts can be scored the same way. The judge's prompts are in [`../prompts/`](../prompts/README.md).

| Dataset | What it predicts | Weights |
| --- | --- | --- |
| `matched_topic` (20 topics on X, Bluesky and Instagram) | Emotion, one of seven classes: happiness, sadness, anger, fear, disgust, surprise or neutral | [`weights/matched_topic.npz`](weights/matched_topic.npz), four fits |
| `matched_user` (602 accounts on X and Instagram) | Emotion, one of four classes: happiness, anger, other_emotion (sadness, fear, disgust or surprise) or neutral; and three yes/no constructs: self-presentation, reactivity and political relevance | [`weights/matched_user.npz`](weights/matched_user.npz), two fits |

Self-presentation: the post reveals something about who the poster is (their life, activities, relationships or tastes) rather than their views on external events. Reactivity: the post is addressed to a specific person, group or piece of content rather than broadcast to a general audience. Political relevance: the post refers to government, elections, politicians, public policy, laws, international relations or political ideologies, or to a social issue that hinges on government action (Methods 2.1).

## Inputs

Each classifier reads the OpenAI `text-embedding-3-large` embedding (3,072 dimensions) of the post's text; on Instagram, the caption. Images and video are not read. The `matched_user` reactivity classifier also reads `is_quote`, from platform metadata: 1 if the post is a quote-tweet (it embeds another user's post), 0 otherwise. Instagram posts are 0.

Before embedding, `predict.py` strips surrounding whitespace, keeps the first 6,000 characters and truncates the result at 8,000 `cl100k_base` tokens, as for the paper's posts. Every embedding, including a supplied one, is normalized to unit length before scoring.

| Input column | Contents |
| --- | --- |
| `text` | The post text or caption. Needed only when the script requests the embeddings. |
| `post_id` | Optional identifier, copied to the output. |
| `is_quote` | Required for `matched_user`: 1 for a quote-tweet, 0 otherwise. |

## Running the classifiers

From the repository root, with Python 3.12. With an OpenAI API key, starting from text (the example file holds two invented posts):

```sh
python -m pip install -r classifiers/requirements.txt
export OPENAI_API_KEY=...
python classifiers/predict.py classifiers/example_posts.csv --dataset matched_user --output predictions.csv
```

The script sends the text to OpenAI's embeddings API, 32 posts per request, billed to the key's account; the classification itself runs locally. Use `--dataset matched_topic` for the seven-class emotion classifier.

Offline, from saved embeddings: supply a NumPy `.npy` matrix with one 3,072-column row per post, in the order of the CSV. The CSV then needs only `post_id` (optional) and, for `matched_user`, `is_quote`. This needs only numpy, pandas and scipy (the repository's `requirements.txt` is enough).

```sh
python classifiers/predict.py posts.csv --dataset matched_user --embeddings embeddings.npy --output predictions.csv
```

From Python: `from classifiers.predict import classify`, then `classify(embeddings, "matched_user", is_quote=flags)`.

The output keeps the input order. `emotion_label` is the most probable class and the `p_<emotion>` columns are probabilities that sum to one. For `matched_user`, each of `self_presentation`, `reactivity` and `political` has a probability `p_<construct>` and a label `<construct>_label`, which is 1 when the probability is 0.5 or more; the three are separate questions. `political` is political relevance (`political_relevance` in Supplementary Table 6b and in [`../prompts/`](../prompts/README.md)). For the four classes of the paper from `matched_topic`, take `emotion_label` and count sadness, fear, disgust and surprise as other_emotion. The script refuses to overwrite an existing file and writes the CSV only after every batch has succeeded.

## How the fits relate to the paper

The fits follow the paper's cross-fitting (Methods 2.3). For `matched_topic`, the 20 topics were split into four folds of five, and fit *k* was trained on the judge-labelled posts of the other three folds. The fits are numbered as the folds of Supplementary Table 6c and the `fold` column of the matched-topic labels, which records the fit that scored each post: always the fit that held out the post's topic (see the [matched-topic README](../matched_topic/README.md#de-identified-labels)). For `matched_user`, the accounts were split into two halves, and each half's posts were scored by the fit trained on the other half. For a new post, `predict.py` averages the class probabilities across the four or two fits; `classify(..., fold=k)` uses fit *k* alone.

Each weight file holds `<construct>_coef` (fold × class × feature) and `<construct>_intercept` (fold × class) for `emotion`, and in `matched_user.npz` also for `self_presentation`, `reactivity` and `political`. The yes/no constructs store one logit, for "present". The reactivity features are the 3,072 embedding values followed by `is_quote`. [`train.py`](train.py) shows the training calculation (scikit-learn 1.7.2); it needs the restricted judge-labelled training posts and their embeddings, which are not in this repository, and `reproduce.py` does not run it.

## Predictions are uncorrected

Averaging these predictions over posts gives uncorrected shares. The classifier does not agree with the judge on every post, so the paper corrects each share with the judge's labels on a random sample of posts from every topic or account on every platform (the label correction, Methods 2.4). To apply the correction to a new corpus, have the judge label a random sample from it. [How the label correction works](../matched_user/label_correction/README.md)

On the 28,797 judge-labelled cohort posts that no `matched_user` fit was trained on, weighted to the sample design, the predicted labels matched the judge's on 78.7% of posts for emotion (four classes), 86.1% for self-presentation, 86.3% for reactivity and 88.9% for political relevance ([Supplementary Table 6b](../matched_user/judge_and_classifier/data/table_s6b_classifier_agreement.csv)). The 24,114 judge-labelled matched-topic posts are the training posts, each scored by the fit trained on the other three folds; on them the `matched_topic` emotion classifier matched the judge on 75.6% of posts in four classes and 74.8% in seven ([Supplementary Table 6c](../matched_topic/classifier_agreement/data/table_s6c_classifier_agreement.csv)). Agreement compares the most probable class with the judge's label; in four classes, sadness, fear, disgust and surprise count as other_emotion for both.
