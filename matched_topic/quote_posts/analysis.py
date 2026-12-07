"""Supplementary Note 2: anger in quote-posts and in other posts on the same topic, on X and Bluesky."""

from pathlib import Path

import pandas as pd

from matched_topic.common import paired_test


def main(data: Path, output: Path) -> None:
    totals = pd.read_csv(data / "quote_post_totals.csv")
    totals["anger_pct"] = 100 * totals.corrected_anger / totals.corrected_emotional
    rows = []
    for platform, group in totals.groupby("platform"):
        shares = group.pivot(index="topic", columns="post_type", values="anger_pct")
        counts = group.groupby("post_type").posts.sum()
        rows.append(
            dict(
                platform=platform,
                known_posts=counts.sum(),
                quote_posts=counts["quote"],
                quote_anger_pct=shares.quote.mean(),
                other_anger_pct=shares.other.mean(),
                **paired_test(shares.quote - shares.other),
            )
        )
    pd.DataFrame(rows).to_csv(output / "note2_quote_posts.csv", index=False)
