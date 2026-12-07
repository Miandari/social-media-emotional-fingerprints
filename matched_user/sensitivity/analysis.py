"""Supplementary Figures 4–7 from the released subsampling summaries."""

from pathlib import Path

import pandas as pd

from matched_user.sensitivity.figures import decomposition_figure, shares_figure

# Supplementary Figure 6 shows 20 to 200 posts per account (Methods 3.5); the 10-post cuts stay
# in data/ but are not drawn.
SMALLEST_POSTS_SHOWN = 20
# Supplementary Figure 7: below 50 accounts the three-slope fit is too unstable to show.
SMALLEST_ACCOUNTS_SHOWN = 50


def main(data: Path, output: Path) -> None:
    account_subsets = pd.read_csv(data / "account_subsets.csv")
    # The largest subset size is the full cohort (602 accounts).
    cohort = int(account_subsets.accounts.max())
    shares_figure(
        pd.read_csv(data / "posts_per_account.csv"),
        "posts_per_account",
        "Posts per account and platform",
        [10, 50, 100, 150, 200],
        output / "figS4_posts_per_account.pdf",
        "All posts",
    )
    shares_figure(
        account_subsets,
        "accounts",
        "Number of accounts",
        [25, 100, 200, 300, 400, 500, cohort],
        output / "figS5_account_subsets.pdf",
        f"All {cohort} accounts",
    )
    noise = pd.read_csv(data / "post_sampling_noise.csv")
    decomposition_figure(
        pd.read_csv(data / "decomposition_by_posts.csv"),
        output / "figS6_decomposition_by_posts.pdf",
        size_column="posts_per_account",
        smallest=SMALLEST_POSTS_SHOWN,
        xticks=[SMALLEST_POSTS_SHOWN, 50, 100, 150, 200],
        xlabel="Posts per account and platform",
        full_sample_label="All posts",
        predicted=noise[noise.kind == "predicted_from_post_sampling_noise"],
    )
    decomposition_figure(
        pd.read_csv(data / "decomposition_by_accounts.csv"),
        output / "figS7_decomposition_by_accounts.pdf",
        size_column="accounts",
        smallest=SMALLEST_ACCOUNTS_SHOWN,
        xticks=[SMALLEST_ACCOUNTS_SHOWN, 200, 300, 400, 500, cohort],
        xlabel="Number of accounts",
        full_sample_label=f"All {cohort} accounts",
    )
