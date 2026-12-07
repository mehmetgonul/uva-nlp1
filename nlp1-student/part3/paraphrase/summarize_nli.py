"""Verify paired prediction coverage and summarize SNLI paraphrase robustness."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def summarize(data, predictions, seed):
    counts = defaultdict(Counter)
    seen = set()
    for fold in range(5):
        directory = data / f"seed-{seed}/fold-{fold}"
        meta = json.loads((directory / "metadata.json").read_text())
        if (meta["seed"], meta["fold"]) != (seed, fold):
            raise ValueError(f"Incorrect metadata for fold {fold}")
        expected = {}
        for line in (directory / "paraphrases.jsonl").read_text().splitlines():
            row = json.loads(line)
            field = row["paraphrased_field"]
            other = {"premise": "hypothesis", "hypothesis": "premise"}[field]
            if row[other] != row[f"original_{other}"] or not row[field].strip() or row["row_id"] in seen:
                raise ValueError(f"Invalid or duplicate paraphrase for row {row['row_id']}")
            seen.add(row["row_id"])
            expected[row["row_id"]] = (field, row["label"], row[field] != row[f"original_{field}"])
        fields = Counter(v[0] for v in expected.values())
        if fields != {"premise": meta["num_premise"], "hypothesis": meta["num_hypothesis"]}:
            raise ValueError(f"Incomplete paraphrase groups for fold {fold}")
        covered = {model: set() for model in ["base", "lora", "mlp"]}
        with (predictions / f"fold-{fold}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                idx = int(row["row_id"])
                field, gold, changed = expected[idx]
                model = row["model"]
                if idx in covered[model] or (int(row["seed"]), int(row["fold"]), row["field"], int(row["label"])) != (seed, fold, field, gold):
                    raise ValueError(f"Mismatched prediction for {model} on row {idx}")
                orig, para = int(row["original"]), int(row["paraphrase"])
                if orig not in (-1, 0, 1, 2) or para not in (-1, 0, 1, 2):
                    raise ValueError(f"Invalid stored class for row {idx}")
                covered[model].add(idx)
                for group in (field, "all"):
                    counts[model, group][gold, orig, para, changed] += 1
        if any(ids != expected.keys() for ids in covered.values()):
            raise ValueError(f"Incomplete predictions for fold {fold}")

    summary, metrics = [], []
    labels = ["entailment", "neutral", "contradiction"]
    for (model, group), cells in sorted(counts.items()):
        n = cells.total()
        totals = dict(seed=seed, model=model, paraphrased_field=group, n=n)
        changed = sum(v for (_, a, b, _), v in cells.items() if a != b)
        before = sum(v for (y, a, _, _), v in cells.items() if y == a)
        after = sum(v for (y, _, b, _), v in cells.items() if y == b)
        summary.append(dict(totals, text_changed=sum(v for (_, _, _, t), v in cells.items() if t),
                            original_accuracy=before/n, paraphrase_accuracy=after/n,
                            accuracy_delta=(after-before)/n, prediction_flips=changed, flip_rate=changed/n,
                            correct_to_incorrect=sum(v for (y, a, b, _), v in cells.items() if y == a and y != b),
                            incorrect_to_correct=sum(v for (y, a, b, _), v in cells.items() if y != a and y == b)))
        for version in ("original", "paraphrase"):
            matrix = Counter()
            for (gold, orig, para, _), count in cells.items():
                matrix[gold, orig if version == "original" else para] += count
            rows = []
            for label, name in enumerate(labels):
                hits = matrix[label, label]
                support = sum(v for (g, _), v in matrix.items() if g == label)
                predicted = sum(v for (_, p), v in matrix.items() if p == label)
                rows.append(dict(totals, version=version, label=name, support=support, hits=hits,
                                 misses=support-hits, false_positives=predicted-hits, invalid=matrix[label,-1],
                                 precision=hits/max(1,predicted), recall=hits/max(1,support),
                                 f1=2*hits/max(1,predicted+support)))
            for row in rows:
                metrics.append(dict(row, accuracy=(before if version=="original" else after)/n,
                                    macro_f1=mean(r["f1"] for r in rows)))
    return summary, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary, metrics = summarize(args.data, args.predictions, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("paired-summary", summary), ("class-metrics", metrics)]:
        with (args.output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
