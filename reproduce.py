"""Reproduce the paper's figures and tables.

    python reproduce.py                          every analysis: data/ -> output/
    python reproduce.py matched_user/replies     one or more analyses
    python reproduce.py --labels labels          rebuild every data/ folder from the de-identified
                                                 labels into rebuilt/, render the figures and tables
                                                 there, and compare both with the released files

Each analysis folder holds data/ (released summary statistics) and from_labels.py (how data/
was made from the labels). Folders whose results are computed from data/ also hold analysis.py
and output/ (its figures and tables); the others release final tables only.
"""

import argparse
import hashlib
import importlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
ANALYSES = [
    "matched_topic/emotion_profiles",
    "matched_topic/quote_posts",
    "matched_topic/sensitivity",
    "matched_topic/classifier_agreement",
    "matched_user/label_correction",
    "matched_user/platform_differences",
    "matched_user/behaviour_associations",
    "matched_user/gap_decomposition",
    "matched_user/common_months",
    "matched_user/replies",
    "matched_user/sensitivity",
    "matched_user/judge_and_classifier",
]


def module(folder, name):
    """Import analysis.py or from_labels.py from an analysis folder, if the folder has one."""
    if not (REPO / folder / f"{name}.py").is_file():
        return None
    return importlib.import_module(f"{folder.replace('/', '.')}.{name}")


def render(root, folders):
    """Run each folder's analysis.py on root/<folder>/data, writing root/<folder>/output."""
    for folder in folders:
        analysis = module(folder, "analysis")
        if analysis is None:
            print(f"  {folder}: final tables in data/, nothing to render", flush=True)
            continue
        output = root / folder / "output"
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True)
        print(f"  {folder}", flush=True)
        analysis.main(root / folder / "data", output)


def verify_checksums(labels):
    sums = labels / "SHA256SUMS"
    if not sums.is_file():
        print("No SHA256SUMS in the labels folder; skipping the checksum check.")
        return
    missing = []
    for line in sums.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = labels / name
        if not path.is_file():
            missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            sys.exit(f"Checksum mismatch for {name}: the file differs from the released labels.")
    if missing:
        print(f"Not in the labels folder, so not checked: {', '.join(missing)}")
    print("Every labels file present matches SHA256SUMS.")


def same_table(a, b):
    left, right = pd.read_csv(a), pd.read_csv(b)
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        return False
    numbers = left.select_dtypes("number").columns
    if not left.drop(columns=numbers).astype(str).equals(right.drop(columns=numbers).astype(str)):
        return False
    try:
        right_numbers = right[numbers].to_numpy(float)
    except ValueError:
        return False
    return np.allclose(left[numbers].to_numpy(float), right_numbers, rtol=1e-10, atol=1e-9, equal_nan=True)


def helvetica_installed():
    """The figures were drawn in Helvetica; elsewhere matplotlib substitutes another font."""
    from matplotlib import font_manager

    try:
        font_manager.findfont("Helvetica", fallback_to_default=False)
    except ValueError:
        return False
    return True


def same_file(a, b):
    if a.suffix == ".csv":
        return same_table(a, b)
    if a.suffix == ".png":
        import matplotlib.image

        return np.array_equal(matplotlib.image.imread(a), matplotlib.image.imread(b))
    return a.read_bytes() == b.read_bytes()


def compare(rebuilt, folders, compare_pdfs=True):
    """Compare each released data/ and output/ file of the given folders with its rebuilt copy."""
    count, differences = 0, []
    for folder in folders:
        for kind in ["data", "output"]:
            released, copy = REPO / folder / kind, rebuilt / folder / kind
            names = {
                p.relative_to(released)
                for p in released.rglob("*")
                if p.is_file() and not p.name.startswith(".")
            }
            if copy.is_dir():
                extra = {p.relative_to(copy) for p in copy.rglob("*") if p.is_file()} - names
                differences += [f"not released: {folder}/{kind}/{name}" for name in sorted(extra)]
            for name in sorted(names):
                if name.suffix == ".pdf" and not compare_pdfs:
                    continue
                count += 1
                if not (copy / name).is_file():
                    differences.append(f"missing: {folder}/{kind}/{name}")
                elif not same_file(copy / name, released / name):
                    differences.append(f"differs: {folder}/{kind}/{name}")
    return count, differences


MARKER = ".made-by-reproduce"


def rebuild(labels, into, folders):
    """Rebuild data/ from the labels into a mirror of the repository, render, and compare."""
    needed = sorted({folder.split("/")[0] for folder in folders})
    absent = [name for name in needed if not (labels / name).is_dir()]
    if absent:
        sys.exit(
            f"{labels} has no {' or '.join(absent)}/ folder; see the de-identified labels in the README."
        )
    verify_checksums(labels)
    if into.exists():
        if any(into.iterdir()) and not (into / MARKER).is_file():
            sys.exit(f"{into} exists and was not made by reproduce.py; choose another --into folder.")
        shutil.rmtree(into)
    into.mkdir(parents=True)
    (into / MARKER).touch()
    # Start from the released data so that analyses not being rebuilt still find their inputs.
    for folder in ANALYSES:
        if (REPO / folder / "data").is_dir():
            shutil.copytree(REPO / folder / "data", into / folder / "data")
    print("Rebuilding data/ from the de-identified labels")
    for folder in folders:
        from_labels = module(folder, "from_labels")
        if from_labels is None:
            continue
        data = into / folder / "data"
        shutil.rmtree(data)
        data.mkdir(parents=True)
        print(f"  {folder}", flush=True)
        from_labels.main(labels, data)
    print("Rendering figures and tables from the rebuilt data")
    render(into, folders)
    compare_pdfs = helvetica_installed()
    count, differences = compare(into, folders, compare_pdfs)
    print(f"Compared {count} released files with their rebuilt copies.")
    if not compare_pdfs:
        print(
            "PDFs not compared: Helvetica is not installed, so the figures were drawn in another font. "
            "Every value they show comes from the data/ and output/ tables and image layers compared above."
        )
    return differences


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "analyses", nargs="*", metavar="FOLDER", help="analysis folders to run (default: all)"
    )
    parser.add_argument(
        "--labels", type=Path, metavar="DIR", help="de-identified labels to rebuild data/ from"
    )
    parser.add_argument(
        "--into", type=Path, default=REPO / "rebuilt", help="where to rebuild (default: rebuilt/)"
    )
    args = parser.parse_args()
    folders = [a.strip("/") for a in args.analyses] or ANALYSES
    unknown = sorted(set(folders) - set(ANALYSES))
    if unknown:
        parser.error(f"unknown analysis folder: {', '.join(unknown)}")
    folders = [f for f in ANALYSES if f in folders]
    sys.path.insert(0, str(REPO))
    if args.labels is None:
        print("Rendering figures and tables from data/")
        render(REPO, folders)
        print("Done. Outputs are in each analysis folder's output/.")
        return
    into = args.into.resolve()
    if (
        into == REPO
        or REPO in into.parents
        and into.relative_to(REPO).parts[0] in {"matched_topic", "matched_user"}
    ):
        parser.error("--into must be outside the analysis folders")
    differences = rebuild(args.labels.resolve(), into, folders)
    if differences:
        print("\n".join(["The rebuilt files differ from the released ones:", *differences]))
        sys.exit(1)
    print(f"Every rebuilt file matches the released one. The rebuilt tree is in {into}.")


if __name__ == "__main__":
    main()
