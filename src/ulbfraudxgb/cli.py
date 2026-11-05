"""Command line: score a CSV of transactions for fraud."""
import argparse
from pathlib import Path

import pandas as pd

from .predict import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ulbfraudxgb", description="Score a CSV of transactions for fraud."
    )
    parser.add_argument("input", type=Path, help="CSV with columns V1..V28 and Amount")
    parser.add_argument("-o", "--output", type=Path,
                        help="output CSV (default: <input>_scored.csv)")
    parser.add_argument("-t", "--threshold", type=float,
                        help="decision threshold (default: the one saved with the model)")
    args = parser.parse_args(argv)

    model = load_model()
    if args.threshold is not None:
        model.threshold = args.threshold
    result = model.predict(pd.read_csv(args.input))

    output = args.output or args.input.with_name(f"{args.input.stem}_scored.csv")
    result.to_csv(output, index=False)
    flagged = int(result["is_flagged"].sum())
    print(f"{len(result)} transactions scored, {flagged} flagged "
          f"at threshold {model.threshold:.2f} -> {output}")