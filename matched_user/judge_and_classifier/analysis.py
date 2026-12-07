"""Supplementary Table 6a: agreement of the judge with itself, with 95% Wilson intervals."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


def main(data: Path, output: Path) -> None:
    counts = pd.read_csv(data / "judge_retest_counts.csv")
    rows = []
    for row in counts.itertuples(index=False):
        lo, hi = binomtest(row.agreements, row.posts).proportion_ci(method="wilson")
        rows.append(
            dict(
                **row._asdict(),
                agreement_pct=100 * row.agreements / row.posts,
                ci_lo=100 * lo,
                ci_hi=100 * hi,
            )
        )
    pd.DataFrame(rows).to_csv(output / "table_s6a_judge_retest.csv", index=False)
