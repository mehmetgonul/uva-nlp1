"""Evaluate saved Part 2 LSTMs on original and paraphrased held-out SNLI pairs."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from functools import cache
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "part2" / "experiment"), str(PROJECT)]
LABELS = ("entailment", "neutral", "contradiction")

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from rnn import experiment
from rnn.rnn_eval import make_loader


def read_fold(directory, model, seed, fold):
    metadata = json.loads((directory / "metadata.json").read_text())
    metrics = json.loads((model.parent / "metric.json").read_text())
    if (metadata["seed"], metadata["fold"], metadata["k"]) != (seed, fold, 5):
        raise ValueError(f"Paraphrases do not match seed {seed}, fold {fold}: {directory}")
    if (metadata["dataset"], metadata["split"]) != ("stanfordnlp/snli", "train"):
        raise ValueError(f"Expected paraphrases of held-out SNLI training pairs: {directory}")
    if (metrics["seed"], metrics["fold"], metrics["num_folds"]) != (seed, fold, 5):
        raise ValueError(f"Checkpoint does not match seed {seed}, fold {fold}: {model}")

    # snli_row is the original SNLI row ID, not the filtered dataset_index.
    with gzip.open(model.parent / "predictions.csv.gz", "rt", newline="") as stream:
        saved = list(csv.DictReader(stream))
    held_out = {int(row["snli_row"]): int(row["label"]) for row in saved}
    if (len(held_out) != len(saved) or len(held_out) != metrics["val_size"]
            or metadata["validation_size"] != metrics["val_size"]):
        raise ValueError(f"Validation coverage differs between checkpoint and paraphrases: {model}")

    rows = [json.loads(line) for line in (directory / "paraphrases.jsonl").read_text().splitlines()
            if line.strip()]
    if not rows or len({row["row_id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected nonempty, distinct paraphrase rows: {directory}")
    counts = Counter(row["paraphrased_field"] for row in rows)
    if counts != {"premise": metadata["num_premise"], "hypothesis": metadata["num_hypothesis"]}:
        raise ValueError(f"Incomplete paraphrase groups: {directory}")
    for row in rows:
        if row["label"] not in (0, 1, 2) or held_out.get(row["row_id"]) != row["label"]:
            raise ValueError(f"Row {row['row_id']} and its label are not in this LSTM's validation fold")
        field = row["paraphrased_field"]
        other = {"premise": "hypothesis", "hypothesis": "premise"}[field]
        if not all(isinstance(row[key], str) for key in
                   ("premise", "hypothesis", "original_premise", "original_hypothesis")):
            raise ValueError(f"Expected text pairs for row {row['row_id']}")
        if not row[field].strip() or row[other] != row[f"original_{other}"]:
            raise ValueError(f"Invalid {field} paraphrase for row {row['row_id']}")
    return rows


@cache
def check_label_mapping(table_path):
    table = torch.load(table_path, map_location="cpu", weights_only=True, mmap=True)
    if tuple(table.get("labels", ())) != LABELS:
        raise ValueError(f"Expected checkpoint label IDs {dict(enumerate(LABELS))}: {table_path}")


def predict(net, rows, prefix, table_path, batch_size, device, *, pair_repeats=1):
    inputs = [dict(premise=row[prefix + "premise"], hypothesis=row[prefix + "hypothesis"],
                   label=row["label"]) for row in rows]
    loader = make_loader(inputs, table_path, pair_repeats=pair_repeats)
    loader = DataLoader(loader.dataset, batch_size=batch_size, shuffle=False, collate_fn=loader.collate_fn)
    result = experiment.evaluate(net, loader, torch.nn.NLLLoss(), device)
    return list(chain.from_iterable(result["predictions"]))


def summarize(records, model, seed, fold):
    summaries = []
    for field in ("all", "premise", "hypothesis"):
        group = [row for row in records if field == "all" or row["field"] == field]
        if not group:
            continue
        gold = [row["label"] for row in group]
        original = [row["original"] for row in group]
        paraphrase = [row["paraphrase"] for row in group]
        before = sum(y == a for y, a in zip(gold, original, strict=True)) / len(group)
        after = sum(y == b for y, b in zip(gold, paraphrase, strict=True)) / len(group)
        flips = sum(a != b for a, b in zip(original, paraphrase, strict=True))
        summaries.append(dict(
            model=model, seed=seed, fold=fold, paraphrased_field=field, n=len(group),
            original_accuracy=before, paraphrase_accuracy=after, accuracy_delta=after - before,
            original_macro_f1=f1_score(gold, original, labels=[0, 1, 2], average="macro", zero_division=0),
            paraphrase_macro_f1=f1_score(gold, paraphrase, labels=[0, 1, 2], average="macro", zero_division=0),
            prediction_flips=flips, flip_rate=flips / len(group),
            correct_to_incorrect=sum(y == a and y != b for y, a, b in zip(gold, original, paraphrase, strict=True)),
            incorrect_to_correct=sum(y != a and y == b for y, a, b in zip(gold, original, paraphrase, strict=True)),
        ))
    return summaries


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path,
                        default=Path("./outputs/conceptnet/temp_tok"))
    parser.add_argument("--run", required=True, help="Saved LSTM run directory name")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "part3" / "paraphrase" / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=range(5), help="Evaluate only this saved fold")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    run_dir = args.models_dir / args.run / f"seed-{args.seed}"
    pattern = "fold-*" if args.fold is None else f"fold-{args.fold}"
    models = [path.with_suffix("") for path in sorted(run_dir.glob(f"{pattern}/model.json"))
              if path.with_suffix(".pt").is_file() and (path.parent / "metric.json").is_file()]
    if not models:
        parser.error(f"No completed checkpoints in {run_dir} for the requested fold(s)")

    output = (args.output_dir or HERE / "results" / args.run) / f"seed-{args.seed}"
    all_records, summaries, seen = [], [], set()
    print(f"Evaluating {len(models)} completed folds for {args.run}, seed={args.seed}", flush=True)
    for path in models:
        fold = int(path.parent.name.removeprefix("fold-"))
        directory = args.data_root / f"seed-{args.seed}" / f"fold-{fold}"
        rows = read_fold(directory, path, args.seed, fold)
        row_ids = {row["row_id"] for row in rows}
        if seen & row_ids:
            raise ValueError("The same SNLI row occurs in more than one validation fold")
        seen.update(row_ids)
        config = json.loads(path.with_suffix(".json").read_text())
        table_path = (path.parent / config["embedding_table"]).resolve()
        check_label_mapping(table_path)
        net = experiment.load(path, device=args.device)
        pair_repeats = config.get("pair_repeats", 1)
        original = predict(net, rows, "original_", table_path, args.batch_size, args.device,
                           pair_repeats=pair_repeats)
        paraphrase = predict(net, rows, "", table_path, args.batch_size, args.device,
                             pair_repeats=pair_repeats)
        del net
        records = [dict(row_id=row["row_id"], fold=fold, seed=args.seed,
                        field=row["paraphrased_field"], label=row["label"], model=args.run,
                        original=a, paraphrase=b)
                   for row, a, b in zip(rows, original, paraphrase, strict=True)]
        write_csv(output / f"fold-{fold}.csv", records)
        summary = summarize(records, args.run, args.seed, fold)
        summaries.extend(summary)
        all_records.extend(records)
        total = summary[0]
        print(f"fold={fold}, n={len(rows)}, original_accuracy={total['original_accuracy']:.4f}, "
              f"paraphrase_accuracy={total['paraphrase_accuracy']:.4f}, "
              f"flip_rate={total['flip_rate']:.4f}", flush=True)
    summaries.extend(summarize(all_records, args.run, args.seed, "pooled"))
    summary_name = "summary.csv" if args.fold is None else f"summary-fold-{args.fold}.csv"
    write_csv(output / summary_name, summaries)
    print(f"Saved paired predictions and summary to {output}")


if __name__ == "__main__":
    main()
