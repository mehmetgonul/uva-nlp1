import itertools
import random

import numpy as np
from datasets import load_dataset


def cross_validation_split(pairs, k, seed=0):
    """Copied from part1/experiment.py (same as project_1/experiment_fork.py), so the folds are identical to Part 1."""
    random.seed(seed)
    pairs = list(pairs)
    ids = list(range(len(pairs)))
    random.shuffle(ids)

    ids_parts = np.array_split(np.array(ids, dtype=object), k)

    cross_validation_sets = {}
    for i in range(k):
        validation_set = [pairs[j] for j in ids_parts[i]]
        training_ids = list(itertools.chain.from_iterable(part for k, part in enumerate(ids_parts) if k != i))
        training_set = [pairs[j] for j in training_ids]
        cross_validation_sets[i] = {
            "training": training_set,
            "validation": validation_set,
            "training_ids": training_ids,
            "validation_ids": ids_parts[i],
        }
    return cross_validation_sets


def snli_cross_validation_sets(k=5, seed=42):
    """SNLI train filtered exactly like project_1/main.py, as (premise, hypothesis, label) tuples, split into k folds."""
    df = load_dataset("stanfordnlp/snli", split="train").to_pandas()
    df = df.loc[df["label"].isin([0, 1, 2])].dropna(subset=["premise", "hypothesis"]).reset_index(drop=True)
    pairs = list(zip(df["premise"].tolist(), df["hypothesis"].tolist(), df["label"].tolist()))
    return cross_validation_split(pairs, k, seed)
