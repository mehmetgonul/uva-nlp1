"""Create the static SNLI folds consumed by the zero-/few-shot generator."""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from part2.lib.dataset import load_snli
from project_1.experiment_fork import cross_validation_split
from part3.zero_one_shot import FOLDS_PATH, SEED
from part3.zero_one_shot.prompts import STATEMENT_PROMPT, demonstration_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FOLDS_PATH)
    args = parser.parse_args()

    rows = load_snli("train")
    row_ids = [row_id for row_id, _ in rows]
    pairs = [
        (STATEMENT_PROMPT.format(row["premise"], row["hypothesis"]).strip(), row["label"])
        for _, row in rows
    ]
    folds = cross_validation_split(pairs, k=5, seed=SEED)
    for fold, data in folds.items():
        # Splitter IDs refer to the filtered dataset. Keep the original SNLI IDs for reporting.
        data["snli_row_ids"] = row_ids
        data["demonstration_order"] = demonstration_order(fold, len(data["training"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "folds.pkl"
        with path.open("wb") as stream:
            pickle.dump([folds], stream, protocol=5)
        path.replace(args.output)


if __name__ == "__main__":
    main()
