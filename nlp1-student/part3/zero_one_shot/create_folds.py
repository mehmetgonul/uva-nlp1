"""Create the static SNLI folds consumed by the zero-/few-shot generator."""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from part2.lib.dataset import load_snli
from project_1.experiment_fork import cross_validation_split
from part3.zero_one_shot.prompts import STATEMENT_PROMPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("part3/zero_one_shot/results/snli_folds.pkl"))
    args = parser.parse_args()

    pairs = [
        (STATEMENT_PROMPT.format(row["premise"], row["hypothesis"]).strip(), row["label"])
        for _, row in load_snli("train")
    ]
    folds = cross_validation_split(pairs, k=5, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "folds.pkl"
        with path.open("wb") as stream:
            pickle.dump([folds], stream, protocol=5)
        path.replace(args.output)


if __name__ == "__main__":
    main()
