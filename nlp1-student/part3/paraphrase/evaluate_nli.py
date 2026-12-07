"""Paired zero-shot evaluation on a completed SNLI paraphrase fold."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from part3.cls_head.classifier_head import load_head, predict_vectors
from part3.cls_head.classifier_training_nli import ClassifierTraining
from part3.zero_one_shot.formatting import parse_generated_string
from part3.zero_one_shot.prompts import STATEMENT_PROMPT, TASK_INSTRUCTIONS
from part3.zero_one_shot.utils.generate import BATCH_SIZE, Generation


def evaluate(rows, args):
    model_name = "qwen-0.5b-base"
    seed, fold = args.seed, args.fold
    head, checkpoint = load_head(args.head_root / f"seed-{seed}/fold-{fold}/classifier.pt")
    if (checkpoint["seed"], checkpoint["fold"]) != (seed, fold):
        raise ValueError("Head checkpoint does not match the requested seed and fold")
    validation = dict(zip(checkpoint["validation_ids"].tolist(),
                          checkpoint["validation_row_ids"].tolist(), strict=True))
    for row in rows:
        if validation.get(row["dataset_index"]) != row["row_id"]:
            raise ValueError(f"Row {row['row_id']} does not belong to the requested validation fold")

    pairs = {version: [(row[prefix + "premise"], row[prefix + "hypothesis"]) for row in rows]
             for version, prefix in [("original", "original_"), ("paraphrase", "")]}
    result = {}
    classifier = ClassifierTraining("cuda", model_name)
    if classifier.representation_config() != checkpoint["representation"]:
        raise ValueError("Frozen backbone representation differs from the training configuration")
    for version, inputs in pairs.items():
        features = classifier._build_vector_matrix(inputs, BATCH_SIZE)
        result["mlp", version] = predict_vectors(head, features, device="cuda")["predicted_labels"].tolist()
    classifier.release_backbone()

    adapter = args.adapter_root / f"seed-{seed}/{model_name}-fold-{fold}/lora-adapter"
    for method, path in [("base", None), ("lora", adapter)]:
        generator = Generation(model_name, "cuda", adapter_path=path, prompt="completion")
        for version, inputs in pairs.items():
            predictions = []
            for start in range(0, len(inputs), BATCH_SIZE):
                statements = [STATEMENT_PROMPT.format(p, h).strip() for p, h in inputs[start:start + BATCH_SIZE]]
                _, texts = generator.generate_greedy_batch(statements, TASK_INSTRUCTIONS)
                predictions.extend(map(parse_generated_string, texts))
            result[method, version] = predictions
        del generator
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, required=True, help="Fold directory produced by paraphrase_nli")
    parser.add_argument("--adapter_root", type=Path, required=True, help="Directory containing seed-N adapters")
    parser.add_argument("--head_root", type=Path, required=True, help="Model directory containing seed-N heads")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.data / "metadata.json").read_text())
    rows = [json.loads(line) for line in (args.data / "paraphrases.jsonl").read_text().splitlines()]
    if (metadata["seed"], metadata["fold"]) != (args.seed, args.fold):
        raise ValueError("Paraphrase dataset does not match the requested seed and fold")
    if len({r["row_id"] for r in rows}) != len(rows) or len(rows) != metadata["num_premise"] + metadata["num_hypothesis"]:
        raise ValueError("Expected distinct rows for the entire fold")
    predictions = evaluate(rows, args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=args.output.parent, newline="", delete=False) as out:
        writer = csv.writer(out)
        writer.writerow(["row_id", "fold", "seed", "field", "label", "model", "original", "paraphrase"])
        for method in ("base", "lora", "mlp"):
            for row, original, paraphrase in zip(rows, predictions[method, "original"],
                                                 predictions[method, "paraphrase"], strict=True):
                writer.writerow([row["row_id"], args.fold, args.seed, row["paraphrased_field"],
                                 row["label"], method, original, paraphrase])
    Path(out.name).replace(args.output)
    print(f"Fold {args.fold}: {len(rows)} paired predictions per model", flush=True)


if __name__ == "__main__":
    main()
