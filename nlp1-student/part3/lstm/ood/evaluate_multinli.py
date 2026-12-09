import argparse
import csv
import json
import sys
from contextlib import ExitStack
from functools import cache
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path[:0] = [str(PROJECT / "part2" / "experiment"), str(PROJECT)]
LABELS = ("entailment", "neutral", "contradiction")
FIELDS = {"text": ("premise", "hypothesis"), "trees": ("premise_parse", "hypothesis_parse")}

import torch
from datasets import load_dataset
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from rnn import experiment
from rnn.rnn_eval import make_loader


def check_label_mapping(labels, source):
    if labels is None or tuple(labels) != LABELS:
        raise ValueError(f"{source}: expected label IDs {dict(enumerate(LABELS))}, got {labels}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path,
                        default=Path(""))
    parser.add_argument("--run", default="*", help="Run directory name or glob pattern")
    parser.add_argument("--fold", type=int, choices=range(5), help="Evaluate only this saved SNLI fold")
    parser.add_argument("--format", choices=FIELDS, default="text", help="MultiNLI input columns to evaluate")
    parser.add_argument("--input-path", type=Path,
                        help="Local validation_mismatched Parquet; default: nyu-mll/multi_nli on Hugging Face")
    parser.add_argument("--output-path", type=Path, default=HERE / "results" / "multinli.csv")
    parser.add_argument("--predictions-path", type=Path, help="Optional per-example predictions CSV")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    fold_pattern = "fold-*" if args.fold is None else f"fold-{args.fold}"
    configs = sorted(args.models_dir.glob(f"{args.run}/seed-*/{fold_pattern}/model.json"))
    models = [path.with_suffix("") for path in configs
              if path.with_suffix(".pt").is_file() and (path.parent / "metric.json").is_file()]
    if not models:
        parser.error(f"No completed checkpoints match --run {args.run!r} in {args.models_dir}")

    if args.input_path is not None:
        dataset = load_dataset("parquet", data_files=str(args.input_path), split="train")
    else:
        dataset = load_dataset("nyu-mll/multi_nli", split="validation_mismatched")
    check_label_mapping(getattr(dataset.features["label"], "names", None), "MultiNLI")
    premise_field, hypothesis_field = FIELDS[args.format]
    rows = [dict(premise=row[premise_field], hypothesis=row[hypothesis_field], label=row["label"])
            for row in dataset]
    if not rows or any(row["label"] not in (0, 1, 2) for row in rows):
        parser.error("Expected nonempty MultiNLI data with labels 0, 1, 2")

    @cache
    def loader_for(table_path, pair_repeats):
        table = torch.load(table_path, map_location="cpu", weights_only=True, mmap=True)
        check_label_mapping(table.get("labels"), str(table_path))
        del table
        # Reuse the training tokenizer, Numberbatch normalization and <sep> encoding.
        loader = make_loader(rows, table_path, pair_repeats=pair_repeats)
        return DataLoader(loader.dataset, batch_size=args.batch_size, shuffle=False,
                          collate_fn=loader.collate_fn)

    columns = ["run", "format", "seed", "fold", "n", "accuracy", "precision", "recall", "f1", "loss"]
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {len(models)} checkpoints on {len(rows)} {args.format} pairs using {args.device}", flush=True)
    with ExitStack() as files:
        stream = files.enter_context(args.output_path.open("w", newline="", encoding="utf-8"))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        prediction_writer = None
        if args.predictions_path is not None:
            args.predictions_path.parent.mkdir(parents=True, exist_ok=True)
            prediction_stream = files.enter_context(args.predictions_path.open("w", newline="", encoding="utf-8"))
            prediction_writer = csv.writer(prediction_stream)
            prediction_writer.writerow(["run", "format", "seed", "fold", "row", "label", "prediction"])
        for path in models:
            config = json.loads(path.with_suffix(".json").read_text())
            table_path = (path.parent / config["embedding_table"]).resolve()
            loader = loader_for(table_path, config.get("pair_repeats", 1))
            net = experiment.load(path, device=args.device)
            result = experiment.evaluate(net, loader, torch.nn.NLLLoss(), args.device)
            predictions = list(chain.from_iterable(result["predictions"]))
            labels = list(chain.from_iterable(result["labels"]))
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels, predictions, labels=[0, 1, 2], average="macro", zero_division=0,
            )
            record = dict(run=path.parents[2].name, format=args.format,
                          seed=int(path.parents[1].name.removeprefix("seed-")),
                          fold=int(path.parent.name.removeprefix("fold-")), n=len(labels),
                          accuracy=result["accuracy"], precision=precision, recall=recall,
                          f1=f1, loss=result["loss"])
            writer.writerow(record)
            stream.flush()
            if prediction_writer is not None:
                prediction_writer.writerows(
                    (record["run"], args.format, record["seed"], record["fold"], row, label, prediction)
                    for row, (label, prediction) in enumerate(zip(labels, predictions, strict=True))
                )
            print(f"{record['run']} seed={record['seed']} fold={record['fold']} "
                  f"accuracy={record['accuracy']:.4f} macro_f1={f1:.4f}", flush=True)
            del net
    print(f"Saved {args.output_path}")


if __name__ == "__main__":
    main()
