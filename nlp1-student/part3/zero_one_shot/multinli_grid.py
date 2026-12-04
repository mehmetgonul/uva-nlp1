"""Prepare and score the crossed MultiNLI validation_mismatched evaluation."""

import argparse
import csv
import hashlib
import itertools
import json
import pickle
import random
import unicodedata
from pathlib import Path

SEED = 42
LABELS = ("entailment", "neutral", "contradiction")
FIELDS = {"text": ("premise", "hypothesis"), "trees": ("premise_parse", "hypothesis_parse")}
# Append greedy groups after the original sampling groups to preserve their IDs.
GRID = [setting for modes in ((0.3, 0.7), ("greedy",))
        for setting in itertools.product(("completion", "completion-alternative"), modes,
                                         range(3), ("base", "0", "1", "2", "3", "4"))]


def pair_key(row, fields):
    return tuple(" ".join(unicodedata.normalize("NFKC", row[f]).casefold().split()) for f in fields)


def prepare(dataset, control):
    import pyarrow.parquet as pq

    rows = pq.read_table(dataset).to_pylist()
    rng = random.Random(SEED)
    parts = [[] for _ in range(5)]
    offset = 0
    for label in range(3):
        indices = [i for i, row in enumerate(rows) if row["label"] == label]
        rng.shuffle(indices)
        for i, row_id in enumerate(indices):
            parts[(i + offset) % 5].append(row_id)
        offset += len(indices)
    assert sorted(itertools.chain.from_iterable(parts)) == list(range(len(rows)))
    ids = [f"{i}:{row['pairID']}" for i, row in enumerate(rows)]
    demos = []
    for fold, held in enumerate(parts):
        rng.shuffle(held)
        blocked = {rows[i]["pairID"] for i in held}
        blocked_keys = {fmt: {pair_key(rows[i], fields) for i in held} for fmt, fields in FIELDS.items()}
        pool = [i for j, part in enumerate(parts) if fold != j for i in part]
        rng.shuffle(pool)
        chosen = []
        for i in pool:
            row = rows[i]
            keys = {fmt: pair_key(row, fields) for fmt, fields in FIELDS.items()}
            if row["pairID"] in blocked or any(k in blocked_keys[fmt] for fmt, k in keys.items()):
                continue
            chosen.append(i)
            if len(chosen) == 2:
                break
            blocked.add(row["pairID"])
            for fmt, key in keys.items():
                blocked_keys[fmt].add(key)
        assert len(chosen) == 2
        demos.append(chosen)
    control.mkdir(parents=True, exist_ok=True)
    for fmt, (premise, hypothesis) in FIELDS.items():
        pairs = [(f"Statement:\nPremise: {r[premise]}\nHypothesis: {r[hypothesis]}", r["label"]) for r in rows]
        folds = {fold: {"training": [pairs[i] for i in demos[fold]], "training_ids": demos[fold],
                        "demonstration_order": [0, 1], "snli_row_ids": ids,
                        "validation": [pairs[i] for i in held], "validation_ids": held}
                 for fold, held in enumerate(parts)}
        with (control / f"{fmt}.pkl").open("wb") as stream:
            pickle.dump([folds], stream, protocol=4)
    reference = dict(dataset="nyu-mll/multi_nli", split="validation_mismatched", seed=SEED,
                     parquet_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                     folds=[[ids[i] for i in part] for part in parts],
                     demonstrations=[[ids[i] for i in chosen] for chosen in demos])
    (control / "reference.json").write_text(json.dumps(reference))
    with (control / "grid.tsv").open("w") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(GRID)


def class_metrics(matrix):
    support = [sum(row) for row in matrix]
    hits = [matrix[i][i] for i in range(3)]
    total = sum(support)
    for i, label in enumerate(LABELS):
        predicted = sum(row[i] for row in matrix)
        yield dict(label=label, n=total, accuracy=sum(hits)/total, support=support[i], hits=hits[i],
                   misses=support[i]-hits[i], precision=hits[i]/predicted if predicted else 0,
                   recall=hits[i]/support[i], invalid=matrix[i][3])


def summarize(control):

    ref = json.loads((control / "reference.json").read_bytes())
    summary = []
    completed = 0
    counted = 0
    with (control / "grid.tsv").open() as stream:
        settings = list(csv.reader(stream, delimiter="\t"))
    # Past sampling-only grids remain reproducible.
    assert len(settings) in (72, len(GRID))
    assert settings == [list(map(str, entry)) for entry in GRID[:len(settings)]]
    for fmt in FIELDS:
        with (control / f"{fmt}.pkl").open("rb") as stream:
            folds = pickle.load(stream)[0]
        for group, (prompt, temperature, shots, adapter) in enumerate(GRID[:len(settings)]):
            stem = control.parent / "predictions" / f"group-{group}" / fmt
            model = "qwen-0.5b-base"
            if adapter != "base":
                stem = stem / f"adapter-{adapter}"
                model += "-ft-lora"
            path = stem / prompt
            if temperature != "greedy":
                path /= f"temperature-{temperature}"
            pooled = [[0]*4 for _ in LABELS]
            for fold, data in folds.items():
                demo = json.loads((path / "demonstrations" / f"fold-{fold}.json").read_bytes())
                expected = [dict(dataset_id=idx, statement=pair[0], label=pair[1])
                            for idx, pair in zip(ref["demonstrations"][fold], data["training"], strict=True)]
                assert demo == expected, (path, fold)
                records = json.loads((path / f"{model}_{shots}-shot_{fold}.json").read_bytes())
                assert len(records) == len(data["validation"])
                cm = [[0]*4 for _ in LABELS]
                for i, (row_id, (statement, label)) in enumerate(zip(ref["folds"][fold], data["validation"], strict=True)):
                    r = records[str(i)]
                    assert (r["dataset_id"], r["sentence"], r["label"]) == (row_id, statement, label)
                    pred = {"A": 0, "B": 1, "C": 2}.get(r["generated_string"].strip(), -1)
                    assert pred == r["predicted_label"]
                    cm[label][pred] += 1
                    pooled[label][pred] += 1
                completed += 1
                counted += len(records)
                summary.extend(dict(format=fmt, adapter=adapter, prompt=prompt, temperature=temperature,
                                    shots=shots, fold=fold, **r) for r in class_metrics(cm))
            summary.extend(dict(format=fmt, adapter=adapter, prompt=prompt, temperature=temperature,
                                shots=shots, fold="pooled", **r) for r in class_metrics(pooled))
    assert completed == len(settings) * 10 and counted == len(settings) * 2 * 9832, (completed, counted)
    out = control.parent / "metrics.csv"
    with out.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    out.with_suffix(".tmp").replace(out)
    print(f"{completed} runs, {counted} predictions verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("--prepare", type=Path, metavar="VALIDATION_MISMATCHED_PARQUET")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.control)
    else:
        summarize(args.control)
