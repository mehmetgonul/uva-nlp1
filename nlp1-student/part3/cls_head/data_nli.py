import itertools
import random

import numpy as np


def cross_validation_split(pairs, k, seed=0):
    """Copied from part1/experiment.py (same as project_1/experiment_fork.py), so the folds are identical to Part 1."""
    random.seed(seed)
    ids = list(range(len(pairs)))
    random.shuffle(ids)

    ids_parts = np.array_split(np.array(ids, dtype=object), k)

    cross_validation_sets = {}
    for i in range(k):
        training_ids = list(itertools.chain.from_iterable(part for k, part in enumerate(ids_parts) if k != i))
        cross_validation_sets[i] = {
            "training_ids": training_ids,
            "validation_ids": ids_parts[i],
        }
    return cross_validation_sets


def load_snli_pairs():
    """Return filtered training pairs and their original SNLI row IDs."""
    from datasets import load_dataset

    df = load_dataset("stanfordnlp/snli", split="train").to_pandas()
    df = df.loc[df["label"].isin([0, 1, 2])].dropna(subset=["premise", "hypothesis"])
    row_ids = df.index.tolist()
    pairs = list(zip(df["premise"].tolist(), df["hypothesis"].tolist(), df["label"].tolist()))
    return pairs, row_ids
