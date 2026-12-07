# Platform differences

Reproduces **Figure 2**, the platform means, gaps, odds ratios and sign tests in the Results sections "The same users were angrier on X and happier on Instagram" and "Quote-tweeting and self-presentation tracked the emotional shift" (the behaviour rates), and the cohort gaps of **Supplementary Note 7.3**.

Each account's label-corrected shares come from `../label_correction/estimator.py`. A platform's profile is the mean share over the accounts that have the share on both platforms, each account weighted equally, and the platform effect is the mean X − Instagram difference (Methods 3.3). Intervals are the 2.5th and 97.5th percentiles over 2,000 account bootstrap resamples, and the bootstrap p-value is 2(k + 1)/2,001, with k the resamples on the less common side of zero (Methods 3.1, Supplementary Note 7.4). The sign tests give the share of accounts whose difference falls on the expected side, with a bootstrap interval and a two-sided binomial test against 50%. The odds ratio restates the two platform means as odds, [p̄X/(1 − p̄X)] / [p̄IG/(1 − p̄IG)].

| File | Contents |
| --- | --- |
| `data/platform_estimates.csv` | `measure`, `scope` (`x`, `instagram`, `x_minus_instagram`), `accounts`, `estimate`, `ci_lo`, `ci_hi` (% for a platform, pp for the difference) and `p_boot`. `anger`, `happiness` and `other_emotion` are shares of emotional posts, each also over `_political` and `_nonpolitical` posts. `emotional` is the share of all posts that are emotional (and of political or non-political posts). `anger_of_all_posts` and `happiness_of_all_posts` are shares of all posts (Note 7.3). `reactivity`, `nonquote_reactivity`, `self_presentation` and `quote_tweeting` are shares of emotional posts (Instagram has no quote-tweets, so its `quote_tweeting` is 0 with `p_boot` 1). |
| `data/sign_tests.csv` | `measure`, the platform it was expected to be `higher_on`, the numbers of accounts with a `positive` and a `negative` difference in that direction, `share_pct` (% of accounts on the expected side, ties counted as one half), `ci_lo`, `ci_hi` (%) and the sign-test `p` (ties dropped). |
| `data/odds_ratios.csv` | X-versus-Instagram `odds_ratio` of anger and happiness among emotional posts, with `ci_lo` and `ci_hi`. |
| `data/scatter_layers/fig2b_anger.png`, `fig2c_happiness.png` | Transparent images with one marker per account for Figure 2b–c, as in the published figure, rendered at the panels' exact size and within its axis limits (601 of the 602 accounts in each; see below). |
| `output/fig2_platform_differences.pdf` | Figure 2, drawn by `analysis.py` from `platform_estimates.csv` and the two point layers; the axis limits are named constants in `figures.py`. |

**Account-level information.** The only account-level information in this folder is the two point layers: one marker per account, as in the published Figure 2b–c, drawn within the published axis limits. No account's value is released as a number; every CSV holds statistics over accounts.

**Axis limits.** Label-corrected shares are not truncated, so they can fall below 0% or above 100% (see [`../label_correction`](../label_correction)). The limits of panels b and c (−3% to 103% on both axes) are those of the published figure, so one account in each panel lies outside the plotted range and its marker is not drawn; the estimates include it.

`from_labels.py` averages each account's shares from `estimator.py` over the accounts and over the resamples in `labels/matched_user/bootstrap_accounts.npz`, and renders the point layers.
