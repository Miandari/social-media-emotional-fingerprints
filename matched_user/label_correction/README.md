# Label correction

Reproduces the **label correction behind every matched-user estimate** (Methods 2.4, Supplementary Note 7.1) and **Supplementary Table 7** (accounts entering each analysis).

`estimator.py` corrects every share for every account on every platform (a cell). Each share is the ratio of two corrected counts (Methods 2.4, equation 1): the classifier's probabilities summed over the cell's N posts, plus N/m times the judge-minus-classifier differences summed over the m posts the judge labelled (up to 40 per cell). Written as a correction of the classifier share s, the corrected share is s + w·dn/B − s·w·dd/B, where w = N/m, dn and dd are the summed differences for the numerator and the denominator, and B is the corrected denominator. `estimator.py` also computes each cell's sampling covariance of the shares, used to disattenuate correlations and slopes (Supplementary Notes 7.1–7.2). Political and non-political subsets weight each post by its political-relevance probability (classifier) or label (judge).

**Worked example** (computed from `data/label_correction.csv`; the paper does not print it). Across 602 accounts on X, anger was 45.09% of emotional posts before correction. The numerator adjustment of −0.09 pp and the denominator adjustment of +0.94 pp give 45.94%, the X bar for anger in Figure 2a.

**Shares are not truncated.** Each share is a ratio of corrected counts estimated from up to 40 judge-labelled posts per cell, so it can fall below 0% or above 100%. On the released labels, the anger, happiness and other-emotion shares of emotional posts range from −7.2% to 101.5% (45 of the 3,612 values, 602 accounts on two platforms, lie outside 0–100%). The smaller subsets spread further: the shares of non-political emotional posts range from −53.7% to 187.5%, and the anger and happiness shares of emotional quote-tweets, the smallest subsets, from −254.9% to 355.7%. These values enter every mean, correlation and regression unchanged.

**Denominator bound.** `estimator.py` bounds B to between a third and three times the classifier's sum, so that a small cell cannot divide by a count near zero. Methods 2.4 describes it. When the bound binds, the share is s + w(dn − s·dd)/B with the bounded B. That is not A/B (A the corrected numerator), but it keeps the anger, happiness and other-emotion shares of the same posts summing to one. The matched-topic code divides the corrected numerator by the bounded denominator instead; the two agree unless the bound binds, and in the matched-topic data it never binds. On the released labels, counting the cells in which the share is defined, it binds in (`data/denominator_bound.csv`):

- 9 of the 1,204 cells for every share of emotional posts: anger, happiness, other emotion, reactivity, non-quote reactivity, self-presentation, quote-tweeting and undirected quote-tweeting, and the anger, happiness, reactivity and self-presentation shares without quote-tweets;
- 15 of 1,204 for the anger, happiness and other-emotion shares of political emotional posts;
- 46 of 1,203 for the same shares of non-political emotional posts, and 22 of 1,203 for the share of non-political posts that are emotional;
- 7 of the 553 X cells for the anger and happiness shares of emotional quote-tweets (Instagram has none).

It never binds for the shares of all posts (`emotional`, `anger_of_all_posts`, `happiness_of_all_posts`, `quote_tweeting_of_all_posts`) or for the share of political posts that are emotional.

**Eligibility.** A share is missing when the classifier expects fewer than one post in its denominator (its probabilities there sum to less than 1). The classifier scores every post, so this rule does not depend on which posts the judge labelled. An account enters an analysis only if it has every share the analysis needs: on both platforms, or on X for the quote-tweet analyses.

| File | Contents |
| --- | --- |
| `estimator.py` | The label correction. `account_estimates(labels)` loads the de-identified labels and returns every corrected share, its covariance and the 2,000 account bootstrap resamples; every matched-user `from_labels.py` starts from it. |
| `data/label_correction.csv` | One row per measure and platform. `accounts`: accounts with the share on both platforms. `classifier_mean_pct`: mean classifier share (%). `numerator_adjustment_pp` and `denominator_adjustment_pp`: mean of the two adjustment terms above (pp). Measures as in `../platform_differences/data/platform_estimates.csv`. |
| `data/denominator_bound.csv` | One row per measure: `cells`, the account–platform cells in which the share is defined, and `cells_bound`, those in which the denominator bound binds (Methods 2.4). |
| `data/table_s7_accounts_by_analysis.csv` | Supplementary Table 7: `accounts` entering, and `absent` from, the platform contrasts and gap decomposition (Figs 2 and 5), the political and non-political estimates (Fig. 2a points), every correlation of Figs 3 and 4, the quote-tweets-removed series and the within-account quote-tweet contrast. |
| `output/corrected_platform_means.csv` | The columns of `label_correction.csv` and their sum, `corrected_mean_pct`, for `scope` `x` and `instagram` (%), plus `x_minus_instagram` rows holding the X − Instagram difference of every column (pp, despite the `_pct` suffixes). `analysis.py` checks that `corrected_mean_pct` equals the `estimate` in `platform_estimates.csv` to within 1e-9. |

`from_labels.py` averages the three terms of `estimator.py` over the accounts with each share on both platforms, and counts the accounts with the shares each analysis needs.
