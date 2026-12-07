"""Apply the paper's fitted classifiers to new posts or to their saved text embeddings.

The classifiers of Methods 2.3: logistic regressions on text-embedding-3-large embeddings, fitted once
per held-out fold, whose agreement with the judge is given in Supplementary Table 6b and 6c.

    python classifiers/predict.py POSTS.csv --dataset matched_user --output OUT.csv
    python classifiers/predict.py POSTS.csv --dataset matched_user --output OUT.csv --embeddings X.npy

Without --embeddings, each post's text is sent to OpenAI's embeddings API (set OPENAI_API_KEY).
With --embeddings, the script runs offline on a saved NumPy matrix with one row per post.
From Python (run from the repository root): from classifiers.predict import classify
"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

WEIGHTS = Path(__file__).resolve().parent / "weights"
# Emotion classes in the order of the fitted coefficients.
EMOTIONS = {
    "matched_topic": ("happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral"),
    "matched_user": ("happiness", "anger", "other_emotion", "neutral"),
}
EMBEDDING_MODEL = "text-embedding-3-large"
DIMENSIONS = 3072
# Text limits applied before embedding: characters after stripping whitespace, then cl100k_base tokens.
MAX_CHARACTERS = 6000
MAX_TOKENS = 8000
# Posts per embeddings request, so that a request holds at most 32 x MAX_TOKENS tokens, including for
# long multilingual captions.
API_BATCH = 32
# Rows of a saved embedding matrix scored per step, which bounds memory on large files.
OFFLINE_BATCH = 1024
# The label of a yes/no construct is 1 when its probability is at least this value.
THRESHOLD = 0.5


def classify(embeddings, dataset, *, is_quote=None, fold=None):
    """Return labels and probabilities in input order. By default average across the held-out folds.

    embeddings: one text-embedding-3-large vector (3,072 values) per post; normalized here to unit length.
    dataset: "matched_topic" (seven emotions) or "matched_user" (four emotions, self-presentation,
        reactivity and political relevance).
    is_quote: one 0 or 1 per post, required for matched_user (its reactivity classifier reads it).
    fold: None to average the fits, or one fit: 1 to 4 for matched_topic, 1 or 2 for matched_user.
    """
    if dataset not in EMOTIONS:
        raise ValueError("Choose dataset matched_topic or matched_user")
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != DIMENSIONS or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected one finite 3,072-dimensional embedding per post")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any() or not np.isfinite(norm).all():
        raise ValueError("Embeddings must have a finite, nonzero length")
    # text-embedding-3-large returns vectors of unit length, so this unit-length normalization reproduces
    # the training features up to float32 rounding and matters only for embeddings from other sources.
    x = x / norm

    inputs = {"emotion": x}
    if dataset == "matched_user":
        quote = np.asarray(is_quote)
        if quote.shape != (len(x),) or not np.isin(quote, [0, 1]).all():
            raise ValueError("matched_user requires one 0 or 1 per post for is_quote")
        # Reactivity reads the embedding followed by the quote-tweet indicator.
        reactivity = np.column_stack([x, quote.astype(np.float32)])
        inputs.update(self_presentation=x, reactivity=reactivity, political=x)

    result = {}
    with np.load(WEIGHTS / f"{dataset}.npz", allow_pickle=False) as model:
        n_folds = len(model["emotion_coef"])
        if fold is not None and fold not in range(1, n_folds + 1):
            raise ValueError(f"{dataset} has folds 1 through {n_folds}")
        folds = range(n_folds) if fold is None else [fold - 1]
        for name, features in inputs.items():
            coef, intercept = model[name + "_coef"], model[name + "_intercept"]
            predictions = []
            for i in folds:
                logits = features @ coef[i].T + intercept[i]
                predictions.append(softmax(logits, axis=1) if name == "emotion" else expit(logits[:, 0]))
            p = np.mean(predictions, axis=0)
            if name == "emotion":
                labels = np.asarray(EMOTIONS[dataset])
                result["emotion_label"] = labels[p.argmax(axis=1)]
                for label, column in zip(labels, p.T, strict=True):
                    result["p_" + label] = column
            else:
                result[name + "_label"] = (p >= THRESHOLD).astype(int)
                result["p_" + name] = p
    return pd.DataFrame(result)


def embed(texts, client, tokenizer):
    """Apply the character and token limits, then request one embedding per text (one request)."""
    inputs = [
        tokenizer.decode(tokenizer.encode(t.strip()[:MAX_CHARACTERS], disallowed_special=())[:MAX_TOKENS])
        or " "
        for t in texts
    ]
    response = client.embeddings.create(model=EMBEDDING_MODEL, dimensions=DIMENSIONS, input=inputs)
    ordered = sorted(response.data, key=lambda item: item.index)
    if [item.index for item in ordered] != list(range(len(inputs))):
        raise ValueError("Embedding service returned incomplete or duplicate input indices")
    return np.asarray([item.embedding for item in ordered], dtype=np.float32)


def score_file(args):
    """Score every post of the input CSV in batches and write the predictions to a new CSV."""
    posts = pd.read_csv(args.posts, dtype=str, keep_default_na=False)
    if posts.empty:
        raise ValueError("The input CSV has no posts")
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if not args.output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {args.output.parent}")
    is_quote = None
    if args.dataset == "matched_user":
        if "is_quote" not in posts:
            raise ValueError("Add an is_quote column with 1 for quote-tweets and 0 otherwise")
        if not posts.is_quote.isin(["0", "1"]).all():
            raise ValueError("The is_quote column must contain only 0 and 1")
        is_quote = posts.is_quote.astype(int).to_numpy()

    if args.embeddings:
        vectors = np.load(args.embeddings, mmap_mode="r", allow_pickle=False)
        if vectors.shape != (len(posts), DIMENSIONS):
            raise ValueError("The embedding matrix must have one 3,072-dimensional row per input post")
    else:
        if "text" not in posts or posts.text.str.strip().eq("").any():
            raise ValueError("Provide a non-empty text or caption for each post in the text column")
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY, or pass --embeddings to score saved embeddings offline")
        import tiktoken
        from openai import OpenAI

        client = OpenAI()
        tokenizer = tiktoken.get_encoding("cl100k_base")

    # Publish the CSV only once all batches succeed; on any error the temporary folder and its partial CSV
    # are removed.
    batch_size = OFFLINE_BATCH if args.embeddings else API_BATCH
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        pending = Path(tmp) / "predictions.csv"
        for start in range(0, len(posts), batch_size):
            batch = slice(start, start + batch_size)
            x = vectors[batch] if args.embeddings else embed(posts.text.iloc[batch], client, tokenizer)
            quote = None if is_quote is None else is_quote[batch]
            scores = classify(x, args.dataset, is_quote=quote)
            if "post_id" in posts:
                scores.insert(0, "post_id", posts.post_id.iloc[batch].to_numpy())
            scores.to_csv(pending, mode="a", index=False, header=start == 0)
        # A concurrent run cannot replace an existing output.
        args.output.hardlink_to(pending)
    print(f"Wrote predictions for {len(posts)} posts to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("posts", type=Path, help="input CSV in post order")
    parser.add_argument("--dataset", required=True, choices=list(EMOTIONS))
    parser.add_argument("--output", required=True, type=Path, help="new CSV for labels and probabilities")
    parser.add_argument("--embeddings", type=Path, help="use a saved NumPy matrix and run offline")
    try:
        from openai import OpenAIError  # raised when an embeddings request fails
    except ImportError:  # scoring saved embeddings needs no openai package
        OpenAIError = ValueError
    try:
        score_file(parser.parse_args())
    except (ValueError, OSError, ImportError, OpenAIError) as error:
        parser.exit(1, f"{error}\n")
