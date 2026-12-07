"""Add up the label correction: classifier mean plus the two adjustments gives each platform
mean of Figure 2 and of the behaviour rates (Methods 2.4, Supplementary Note 7.1)."""

from pathlib import Path

import numpy as np
import pandas as pd

COMPONENTS = ["classifier_mean_pct", "numerator_adjustment_pp", "denominator_adjustment_pp"]
# The corrected means must equal the platform estimates of platform_differences/data/ to within
# this many percentage points. The two are computed along different routes from the same shares,
# so they agree to about 1e-13; anything larger means the two data/ folders are out of step.
TOLERANCE = 1e-9


def corrected_means(correction):
    """Corrected mean = classifier mean + numerator adjustment + denominator adjustment, on
    each platform, and every column's X − Instagram difference. One block of three rows (x,
    instagram, x_minus_instagram) per measure, in the order of label_correction.csv."""
    columns = [*COMPONENTS, "corrected_mean_pct"]
    table = correction.copy()
    table["corrected_mean_pct"] = (
        table.classifier_mean_pct + table.numerator_adjustment_pp + table.denominator_adjustment_pp
    )
    rows = []
    for measure, group in table.groupby("measure", sort=False):
        x, instagram = (group[group.platform == platform].iloc[0] for platform in ("x", "instagram"))
        for scope, accounts, values in (
            ("x", x.accounts, x[columns]),
            ("instagram", instagram.accounts, instagram[columns]),
            ("x_minus_instagram", x.accounts, x[columns] - instagram[columns]),
        ):
            rows.append(dict(measure=measure, scope=scope, accounts=accounts, **values))
    return pd.DataFrame(rows).astype({"accounts": int, **dict.fromkeys(columns, float)})


def main(data: Path, output: Path) -> None:
    table = corrected_means(pd.read_csv(data / "label_correction.csv", float_precision="round_trip"))
    estimates = pd.read_csv(
        data.parent.parent / "platform_differences/data/platform_estimates.csv", float_precision="round_trip"
    )
    joined = table.merge(estimates, on=["measure", "scope"], how="outer", validate="one_to_one")
    if (
        len(joined) != len(table)
        or not joined.accounts_x.equals(joined.accounts_y)
        or not np.allclose(joined.corrected_mean_pct, joined.estimate, rtol=0, atol=TOLERANCE)
    ):
        raise ValueError("The corrected means differ from platform_differences/data/platform_estimates.csv")
    table.to_csv(output / "corrected_platform_means.csv", index=False)
