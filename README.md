# Same voices, different emotional fingerprints: The prominence of political anger varies with platform affordances

Code and summary data for the paper. We ask whether political discourse has the same emotional profile on every platform. Across 241,127 posts about the same 20 political topics on X, Bluesky and Instagram, anger was the most common emotion on X and Bluesky, and happiness on Instagram. Across 602 accounts that posted on both X and Instagram, the same accounts were angrier on X and happier on Instagram. Two behaviours, self-presentation and quote-tweeting, accounted for most of that gap.

Every figure in the paper, and Supplementary Tables 1, 2, 5 and 6a, are computed here from the released summary data. Results that need the post-level labels, which are not public, are released as final tables with the code that computed them: the bootstrap intervals, sign tests and odds ratios; Supplementary Tables 3, 6b, 6c and 7; and Supplementary Notes 1, 4.1, 4.2 and 5. `check_paper_numbers.py` compares both kinds of result with the numbers printed in the paper.

## Quick start

With Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python check_paper_numbers.py
```

Installing the pinned packages takes under a minute. `reproduce.py` runs offline in about 10 seconds on a laptop (longer the first time, while Matplotlib builds its font cache) and rewrites the `output/` folder of every analysis. `check_paper_numbers.py` then checks the numbers quoted in the paper against the repository's tables.

## How the repository is organized

Each of the paper's two analyses has a folder, and each analysis within it has a subfolder:

```
matched_topic/            posts about the same 20 political topics on X, Bluesky and Instagram
matched_user/             602 accounts compared with themselves on X and Instagram
classifiers/              the fitted classifiers, for scoring new posts
prompts/                  the judge's four classification prompts
reproduce.py              runs every analysis
check_paper_numbers.py    compares the results with the numbers printed in the paper
```

Every analysis subfolder has these parts:

| Part | Contents |
| --- | --- |
| `README.md` | What the analysis reproduces and how |
| `data/` | The released summary statistics |
| `analysis.py` | Makes the figures and tables in `output/` from `data/` |
| `output/` | The figures (PDF) and tables (CSV) |
| `from_labels.py` | How `data/` was computed from the post-level labels, which are not public |

Some results, such as bootstrap intervals over accounts, can only be computed from the post-level labels. These final tables are released in `data/` and are not copied to `output/`. Three folders hold only such tables and have no `analysis.py` or `output/`: `matched_topic/classifier_agreement`, `matched_user/common_months` and `matched_user/replies`.

`analysis.py` and `from_labels.py` are modules, run through `reproduce.py` from the repository folder. To run a single analysis, name its folder: `python reproduce.py matched_user/gap_decomposition`.

## Where each result is

| Paper | Folder |
| --- | --- |
| Figure 1; Supplementary Tables 1 and 5; Supplementary Notes 7.1 and 7.3 (matched topics) | [matched_topic/emotion_profiles](matched_topic/emotion_profiles) |
| Supplementary Note 2 | [matched_topic/quote_posts](matched_topic/quote_posts) |
| Supplementary Figures 1–3 | [matched_topic/sensitivity](matched_topic/sensitivity) |
| Supplementary Table 4 | [matched_topic/search_terms.csv](matched_topic/search_terms.csv) |
| Supplementary Table 6c | [matched_topic/classifier_agreement](matched_topic/classifier_agreement) |
| Label correction (Methods 2.4; Supplementary Notes 7.1, 7.2 and 7.4 for the matched users); Supplementary Table 7 | [matched_user/label_correction](matched_user/label_correction) |
| Figure 2; the behaviour rates, odds ratios and sign tests in Results; Supplementary Note 7.3 (matched users) | [matched_user/platform_differences](matched_user/platform_differences) |
| Figures 3 and 4; the quote-tweet correlations, the quote-tweet contrast and the share of quote-tweets directed at others in Results | [matched_user/behaviour_associations](matched_user/behaviour_associations) |
| Figure 5; Supplementary Tables 2 and 3; Supplementary Notes 4.1, 4.2 and 4.4 | [matched_user/gap_decomposition](matched_user/gap_decomposition) |
| Supplementary Note 1 | [matched_user/common_months](matched_user/common_months) |
| Supplementary Note 5 | [matched_user/replies](matched_user/replies) |
| Supplementary Figures 4–7; Supplementary Note 4.3 | [matched_user/sensitivity](matched_user/sensitivity) |
| Supplementary Table 6a–b; the cohort counts in Methods 1.2 | [matched_user/judge_and_classifier](matched_user/judge_and_classifier) |
| Supplementary Note 3 (prompts) | [prompts](prompts) |

## Data availability

The repository contains summary statistics, the fitted classifiers, the search terms and the judge's prompts. Post text is not included, in keeping with the platforms' data-sharing policies. Post-level labels are not public: the study's ethics protocol (University of Toronto Research Ethics Board, protocol 00049820) permits the release of aggregate statistics and code only. The only account-level information in the repository is what Figures 2–4 show: image layers that draw one marker per account, as in the published figures, and the ends of the fitted lines in Figures 3 and 4 and the axis limits, rounded to whole percentage points. Researchers can request the de-identified post-level labels, described in `matched_topic/README.md` and `matched_user/README.md`, from Mostafa Miandari Hossein (mostafa.miandari@gmail.com); post text is not shared. A request states its research aims and the fields it needs and includes the requester's own ethics approval, and the recipient agrees in writing not to redistribute the data or attempt to re-identify anyone.

With the de-identified labels in a folder named `labels/`, one command rebuilds every `data/` folder from them, renders the figures and tables from the rebuilt data, and compares each file with the released one:

```sh
python reproduce.py --labels labels
```

The rebuilt copies go to `rebuilt/`, and the released files are left untouched. The label files are described in [matched_topic/README.md](matched_topic/README.md) and [matched_user/README.md](matched_user/README.md). If the labels come with a `SHA256SUMS` file, the command first checks that they arrived intact.

## What this repository does not reproduce

- Collecting the posts and assembling the cohort (Methods 1), including the counts of posts removed and accounts excluded.
- The judge's labels themselves, the development of the prompts and their validation against human raters (Methods 2.2). The prompts are in [prompts](prompts).
- The share of "ambiguous" reactivity and self-presentation ratings and the check that counting them as absent leaves the results unchanged (Methods 2.2). The post-level labels already count ambiguous ratings as present.
- Fitting the classifiers and scoring the posts (Methods 2.3). The labels carry the classifiers' probabilities as computed for the paper; they cannot be recomputed from the released weights because the posts' embeddings are not released, and the matched-user classifier's 24,518 training posts include posts from accounts outside the final cohort. [classifiers/train.py](classifiers/train.py) documents the calculation.
- The check of the self-presentation prompt's personal-feeling rule (Supplementary Note 3.5) and the image check (Supplementary Note 6).
- The share of replies among the X posts collected before the 200-post limit (Methods 1.2).

## Classifying new posts

The fitted classifiers predict emotions (and, for the matched-user analysis, self-presentation, reactivity and political relevance) from OpenAI `text-embedding-3-large` embeddings of a post's text. Their predictions are uncorrected: the paper corrects them with the judge's labels on a random sample of posts. See [classifiers/README.md](classifiers/README.md).

## Requirements

Python 3.12 with the versions pinned in `requirements.txt` (NumPy, pandas, SciPy, Matplotlib, Pillow and their dependencies). The analyses need no network access and run in well under a minute; the rebuild from labels takes under a minute. Tested with Python 3.12.2 on macOS 26.

The figures use Helvetica. Where it is not installed, Matplotlib substitutes another font, so `reproduce.py` rewrites the PDFs with different glyphs while every table stays identical, and `reproduce.py --labels` compares the PDFs only where Helvetica is available.

## Licence

Code (the `.py` files and requirements files): MIT ([LICENSE](LICENSE)). Everything else, including the summary data and image layers in `data/`, the figures and tables in `output/`, the search terms, the classifier weights, the example posts and the prompts: CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).
