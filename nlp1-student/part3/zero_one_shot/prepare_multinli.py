"""Prepare the paired text/tree MultiNLI evaluation from the two published parquets."""

import hashlib
import json
import pickle
import random
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

CONTROL = Path(__file__).resolve().parent / "results/multinli-mismatched-lora/control"
REVISION = "da70db2af9d09693783c3320c4249840212ee221"
FORMATS = {"text": ("premise", "hypothesis"), "trees": ("premise_parse", "hypothesis_parse")}
LABELS = ["entailment", "neutral", "contradiction"]
SEED = 42


def pair_key(row, fields):
    return tuple(" ".join(unicodedata.normalize("NFKC", row[f]).casefold().split()) for f in fields)


def example(row, fmt):
    premise, hypothesis = FORMATS[fmt]
    return f"Statement:\nPremise: {row[premise]}\nHypothesis: {row[hypothesis]}"


def select_demos(train, validation):
    """Select two distinct training pairs for every adapter, in the same order."""
    excluded_ids = {row["pairID"] for row in validation}
    excluded_pairs = {fmt: {pair_key(row, fields) for row in validation} for fmt, fields in FORMATS.items()}
    indices = list(range(train.num_rows))
    random.Random(SEED).shuffle(indices)
    selected = []
    for index in indices:
        row = train.slice(index, 1).to_pylist()[0]
        if row["label"] not in range(len(LABELS)) or row["pairID"] in excluded_ids:
            continue
        keys = {fmt: pair_key(row, fields) for fmt, fields in FORMATS.items()}
        if any(not all(key) or key in excluded_pairs[fmt] for fmt, key in keys.items()):
            continue
        selected.append((f"train:{index}:{row['pairID']}", row))
        if len(selected) == 2:
            return selected
        excluded_ids.add(row["pairID"])
        for fmt, key in keys.items():
            excluded_pairs[fmt].add(key)
    raise ValueError("MultiNLI train has fewer than two eligible distinct pairs")


def prepare(control):
    dataset = control / "validation.parquet"
    training = control / "train.parquet"
    rows = pq.read_table(dataset).to_pylist()
    columns = ["pairID", "label", *FORMATS["text"], *FORMATS["trees"]]
    selected = select_demos(pq.read_table(training, columns=columns), rows)
    # The published validation split repeats some pair IDs, so include row numbers.
    ids = [f"{i}:{row['pairID']}" for i, row in enumerate(rows)]
    manifests = {}
    for fmt in FORMATS:
        demos = [{"dataset_id": idx, "statement": example(row, fmt), "label": row["label"]}
                 for idx, row in selected]
        validation = [(example(row, fmt), row["label"]) for row in rows]
        data = {
            "training": [(r["statement"], r["label"]) for r in demos],
            "validation": validation,
            "demonstration_order": list(range(len(demos))),
            "snli_row_ids": ids + [r["dataset_id"] for r in demos],
            "training_ids": range(len(ids), len(ids) + len(demos)),
            "validation_ids": range(len(ids)),
        }
        # The generator selects a LoRA adapter by SNLI fold index.
        with (control / f"{fmt}.pkl").open("wb") as stream:
            pickle.dump([dict.fromkeys(range(5), data)], stream, protocol=4)
        manifests[fmt] = demos

    with training.open("rb") as stream:
        train_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    reference = {
        "dataset": "nyu-mll/multi_nli", "revision": REVISION,
        "split": "validation_mismatched", "demonstration_split": "train",
        "parquet_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "train_parquet_sha256": train_sha,
        "conditions": FORMATS, "seed": SEED, "demonstrations": manifests, "labels": LABELS,
        "examples": list(zip(ids, (row["label"] for row in rows), strict=True)),
    }
    (control / "reference.json").write_text(json.dumps(reference))


if __name__ == "__main__":
    prepare(CONTROL)
