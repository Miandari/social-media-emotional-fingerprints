"""Label-corrected shares for every account on every platform.

A cell is one account on one platform. Each share is the ratio of two corrected counts
(Methods 2.4, equation 1): the classifier's summed probabilities over the cell's N posts,
plus N/m times the summed judge-minus-classifier differences on the m posts the judge
labelled. The sampling covariance of every pair of shares in a cell comes from the same
judge-labelled posts (Supplementary Note 7.1). The two platforms are sampled independently.

The corrected denominator B is bounded to between 1/CLIP_FACTOR and CLIP_FACTOR times the
classifier's sum, and the share is computed as s + w (dn - s dd) / B (see `correct`). While the
bound does not bind, this is A / B, with A the corrected numerator. When it binds, the share is
s + w (dn - s dd) / B with the bounded B, which is not A / B but keeps the anger, happiness and
other-emotion shares of the same posts summing to one. The matched-topic code divides the
corrected numerator by the bounded denominator instead; the two agree unless the bound binds,
and in the matched-topic data it never binds. Where it binds here is listed in
label_correction/README.md.

Every matched-user `from_labels.py` starts from `account_estimates(labels)`.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from matched_user.common import MODEL

# Shares reported for each platform (Figure 2, Supplementary Note 7.3 and the behaviour rates).
PLATFORM_MEASURES = (
    *(
        f"{emotion}{subset}"
        for emotion in ("anger", "happiness", "other_emotion", "emotional")
        for subset in ("", "_political", "_nonpolitical")
    ),
    "anger_of_all_posts",
    "happiness_of_all_posts",
    "nonquote_reactivity",
    "self_presentation",
    "reactivity",
    "quote_tweeting",
)

JUDGE_SAMPLE_PER_CELL = 40  # up to 40 judge-labelled posts per account and platform (Methods 2.4)
# Safeguard on the denominator of every share: the corrected denominator is kept between
# 1/CLIP_FACTOR and CLIP_FACTOR times the classifier's sum, so that a small cell cannot divide by a
# number near zero. Methods 2.4 describes it in words; equation 1 does not show it.
CLIP_FACTOR = 3


def load_posts(labels: Path) -> pd.DataFrame:
    """Join classifier predictions, judge labels and design flags, one row per post."""
    folder = Path(labels) / "matched_user"
    posts = pd.read_csv(folder / "classifier_predictions.csv", float_precision="round_trip")
    posts = posts.sort_values("row_number", ignore_index=True)
    if not np.array_equal(posts.row_number, np.arange(1, len(posts) + 1)):
        raise ValueError("Expected one row per anonymous row number, starting at one")
    if set(posts.platform) != {"x", "instagram"}:
        raise ValueError("Unexpected platform in classifier_predictions.csv")
    judge = pd.read_csv(folder / "judge_labels.csv")
    if not judge.row_number.isin(posts.row_number).all() or judge.isna().any().any():
        raise ValueError("Unmatched or incomplete judge labels")
    posts = posts.merge(judge, on="row_number", how="left", validate="one_to_one")
    design = pd.read_csv(folder / "post_design.csv.gz")
    if set(design.row_number) != set(posts.row_number):
        raise ValueError("post_design.csv.gz must list every post")
    posts = posts.merge(design, on="row_number", how="left", validate="one_to_one")
    for flag in ["in_training", "in_common_month", "is_quote"]:
        if not posts[flag].isin([0, 1]).all():
            raise ValueError(f"Missing or invalid {flag}")
    if (posts.in_training.eq(1) & posts.judge_emotion_label.isna()).any():
        raise ValueError("Every classifier training post must be in the judge sample")
    return posts


def load_resamples(labels: Path, accounts: np.ndarray) -> np.ndarray:
    """The 2,000 account bootstrap resamples (positions into the sorted account list)."""
    with np.load(Path(labels) / "matched_user/bootstrap_accounts.npz") as archive:
        ids, resamples = archive["account_ids"], archive["resamples"]
    if not np.array_equal(ids, accounts):
        raise ValueError("Bootstrap resamples use a different account list")
    if resamples.shape != (2000, len(accounts)) or resamples.min() < 0 or resamples.max() >= len(accounts):
        raise ValueError("Invalid bootstrap resamples")
    return resamples


def load_resampling_draws(labels: Path, accounts: np.ndarray) -> dict:
    """Saved random draws over accounts, as positions into the sorted account list.

    permutations (2000, accounts): donor accounts for the permutation check (Note 4.1)
    split_halves (2, 200, accounts / 2): training halves for the split-half check (Note 4.2),
        one set per emotion
    common_month_bootstrap (2000, accounts): bootstrap resamples for Supplementary Note 1
    account_subset_<n> (1000, n): account subsets for Supplementary Figures 5 and 7
    """
    with np.load(Path(labels) / "matched_user/resampling_draws.npz") as archive:
        draws = {name: archive[name] for name in archive.files}
    if not np.array_equal(draws.pop("account_ids"), accounts):
        raise ValueError("Resampling draws use a different account list")
    return draws


def cell_index(posts: pd.DataFrame, accounts: np.ndarray) -> np.ndarray:
    """Cell 2a is account a on X; cell 2a + 1 is the same account on Instagram."""
    return 2 * pd.Index(accounts).get_indexer(posts.account_id) + posts.platform.eq("instagram").to_numpy()


@dataclass
class PostTerms:
    """Per-post numerators and denominators of every share, and their judge corrections."""

    names: list
    numerator: np.ndarray  # classifier, all posts
    denominator: np.ndarray
    delta_num: np.ndarray  # judge minus classifier, judge-labelled posts only
    delta_den: np.ndarray
    cell: np.ndarray
    labelled: np.ndarray


def post_ratios(posts: pd.DataFrame, judge: bool, model_only: bool = False):
    """Numerator and denominator of every share, per post.

    From the classifier, each post contributes its probabilities; from the judge, its 0/1
    labels. Emotional posts are the denominator of every emotion and behaviour share. A
    quote-tweet counts as quote-tweeting whether or not it was rated reactive.
    """
    if judge:
        emotion = posts.judge_emotion_label
        anger, happiness, other = (
            emotion.eq(e).to_numpy(float) for e in ("anger", "happiness", "other_emotion")
        )
        reactive, presenting = (
            posts[f"judge_{b}_label"].to_numpy() for b in ("reactivity", "self_presentation")
        )
    else:
        anger, happiness, other, reactive, presenting = (
            posts[f"p_{name}"].to_numpy()
            for name in ("anger", "happiness", "other_emotion", "reactivity", "self_presentation")
        )
    emotional = anger + happiness + other
    quote = posts.is_quote.to_numpy()
    terms = {
        "anger": (anger, emotional),
        "happiness": (happiness, emotional),
        "nonquote_reactivity": (emotional * reactive * (1 - quote), emotional),
        "self_presentation": (emotional * presenting, emotional),
        "quote_tweeting": (emotional * quote, emotional),
    }
    if not model_only:
        if judge:
            political = posts.judge_political_label.to_numpy()
        else:
            political = posts.p_political.to_numpy()
        everything = np.ones_like(political)
        terms["reactivity"] = (emotional * reactive, emotional)
        terms["quote_tweeting_of_all_posts"] = (quote, np.ones_like(quote))
        terms["undirected_quote_tweeting"] = (emotional * quote * (1 - reactive), emotional)
        for subset, weight in [("", everything), ("_political", political), ("_nonpolitical", 1 - political)]:
            for name, numerator in [("anger", anger), ("happiness", happiness), ("other_emotion", other)]:
                terms[f"{name}{subset}"] = (numerator * weight, emotional * weight)
            terms[f"emotional{subset}"] = (emotional * weight, weight)
        terms["anger_of_all_posts"] = (anger, everything)
        terms["happiness_of_all_posts"] = (happiness, everything)
        for name, numerator in [
            ("anger", anger),
            ("happiness", happiness),
            ("reactivity", reactive * emotional),
            ("self_presentation", presenting * emotional),
        ]:
            terms[f"{name}_no_quote_tweets"] = (numerator * (1 - quote), emotional * (1 - quote))
        for name, numerator in [("anger", anger), ("happiness", happiness)]:
            terms[f"{name}_quote_tweets_only"] = (numerator * quote, emotional * quote)
    numerators, denominators = zip(*terms.values())
    return list(terms), np.column_stack(numerators), np.column_stack(denominators)


def prepare(posts: pd.DataFrame, cell: np.ndarray, model_only: bool = False) -> PostTerms:
    labelled = posts.judge_emotion_label.notna().to_numpy()
    names, numerator, denominator = post_ratios(posts, judge=False, model_only=model_only)
    _, judge_num, judge_den = post_ratios(posts.loc[labelled], judge=True, model_only=model_only)
    return PostTerms(
        names,
        numerator,
        denominator,
        judge_num - numerator[labelled],
        judge_den - denominator[labelled],
        cell,
        labelled,
    )


def correct(sn, sd, dn, dd, n, m):
    """Corrected ratio from classifier sums (sn, sd) and judge-minus-classifier sums (dn, dd).

    With weight w = N/m, the ratio is s + w (dn - s dd) / B, where s = sn/sd is the classifier
    share and B = sd + w dd is the corrected denominator, bounded to [sd / CLIP_FACTOR,
    CLIP_FACTOR sd]. Unless the bound binds, this equals A / B, with A = sn + w dn the corrected
    numerator. When it binds, the ratio uses the bounded B and is not A / B, but the anger,
    happiness and other-emotion shares of the same posts still sum to one, because their
    numerators add up to the denominator. The matched-topic code divides the corrected numerator
    by the bounded denominator; the two agree unless the bound binds, and in the matched-topic
    data it never binds. Returns the ratio and B.
    """
    weight = (n / m)[:, None]
    share = np.divide(sn, sd, out=np.zeros_like(sn), where=sd > 0)
    base = np.where(sd > 0, sd, 1)
    denominator = np.clip(base + dd * weight, base / CLIP_FACTOR, CLIP_FACTOR * base)
    return share + weight * (dn - share * dd) / denominator, denominator


def _cell_sums(values, index, keep, cells):
    return np.stack([np.bincount(index[keep], column[keep], minlength=cells) for column in values.T], axis=1)


def cell_estimates(terms: PostTerms, mask=None, census_totals=None, return_parts=False):
    """Corrected shares and their sampling covariance for every cell.

    `mask` restricts the shares to a domain within each cell (for example, the months in
    which an account posted on both platforms) while keeping the cell's own N/m weight.
    `census_totals` adds fully observed counts, such as judge-labelled replies, to the
    classifier sums of each cell.

    Returns shares of shape (accounts, 2, measures) and covariances of shape
    (accounts, 2, measures, measures); platform 0 is X and 1 is Instagram. A share is
    missing (NaN) when the classifier expects fewer than one post in its denominator.
    """
    cell, labelled = terms.cell, terms.labelled
    n = np.bincount(cell)
    m = np.bincount(cell[labelled], minlength=len(n))
    if mask is None:
        mask = np.ones(len(cell), bool)
    sn = _cell_sums(terms.numerator, cell, mask, len(n))
    sd = _cell_sums(terms.denominator, cell, mask, len(n))
    if census_totals is not None:
        known_num, known_den = census_totals
        if known_num.shape != sn.shape or known_den.shape != sd.shape:
            raise ValueError("Census counts must align with cells and measures")
        sn += known_num
        sd += known_den
    dn = _cell_sums(terms.delta_num, cell[labelled], mask[labelled], len(n))
    dd = _cell_sums(terms.delta_den, cell[labelled], mask[labelled], len(n))
    ratio, denominator = correct(sn, sd, dn, dd, n, m)

    # Delta-method covariance of the ratios (Supplementary Note 7.1): residuals
    # r = (g - s) - R (h - t) on the judge-labelled posts, scaled by N^2 (1/m - 1/N) / B^2.
    residual = (terms.delta_num - ratio[cell[labelled]] * terms.delta_den) * mask[labelled, None]
    groups = np.split(np.argsort(cell[labelled], kind="stable"), m.cumsum()[:-1])
    covariance = np.array([np.atleast_2d(np.cov(residual[i].T)) for i in groups])
    covariance *= (n**2 * (1 / m - 1 / n))[:, None, None]
    covariance /= denominator[:, :, None] * denominator[:, None, :]
    ratio[sd < 1] = np.nan
    shares = ratio.reshape(-1, 2, ratio.shape[-1])
    covariance = covariance.reshape(-1, 2, *covariance.shape[1:])
    if return_parts:
        parts = dict(
            sn=sn, sd=sd, dn=dn, dd=dd, weight=(n / m)[:, None], denominator=denominator, ratio=ratio
        )
        return shares, covariance, parts
    return shares, covariance


@dataclass
class AccountEstimates:
    posts: pd.DataFrame
    accounts: np.ndarray  # sorted anonymous account ids
    terms: PostTerms
    shares: np.ndarray  # (accounts, 2, measures), fractions; platform 0 = X, 1 = Instagram
    covariance: np.ndarray  # (accounts, 2, measures, measures)
    resamples: np.ndarray  # (2000, accounts) bootstrap draws of account positions
    correction_parts: dict

    @property
    def names(self):
        return self.terms.names

    def share(self, name):
        """(accounts, 2) array of one share on X and Instagram."""
        return self.shares[:, :, self.names.index(name)]

    def model_gaps(self):
        """X minus Instagram for the five Figure 5 measures, and the covariance of their errors."""
        k = len(MODEL)
        if self.names[:k] != list(MODEL):
            raise ValueError("The Figure 5 measures must come first")
        gaps = self.shares[:, 0, :k] - self.shares[:, 1, :k]
        noise = self.covariance[:, :, :k, :k].sum(axis=1)
        return gaps, noise


@cache
def account_estimates(labels: Path) -> AccountEstimates:
    """Load the de-identified labels once and correct every share in every cell."""
    labels = Path(labels).resolve()
    posts = load_posts(labels)
    accounts = np.sort(posts.account_id.unique())
    cell = cell_index(posts, accounts)
    labelled = posts.judge_emotion_label.notna().to_numpy()
    per_cell = np.bincount(cell[labelled], minlength=2 * len(accounts))
    if not np.array_equal(per_cell, np.minimum(np.bincount(cell), JUDGE_SAMPLE_PER_CELL)):
        raise ValueError("The judge sample differs from the 40-per-cell design")
    terms = prepare(posts, cell)
    shares, covariance, parts = cell_estimates(terms, return_parts=True)
    return AccountEstimates(
        posts, accounts, terms, shares, covariance, load_resamples(labels, accounts), parts
    )
