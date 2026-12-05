import argparse
import json
from pathlib import Path
import random

import torch

from .classifier_head import default_device, load_head, predict_vectors
from .vector_cache import _atomic_save, _load_payload


def _validation_ids(size, k, fold, seed):
    """Reproduce the Part 1 split without constructing all training copies."""
    if not 2 <= k <= size or not 0 <= fold < k:
        raise ValueError("Invalid checkpoint fold or number of folds")
    ids = list(range(size))
    random.Random(seed).shuffle(ids)
    width, remainder = divmod(size, k)
    start = fold * width + min(fold, remainder)
    stop = start + width + int(fold < remainder)
    return torch.tensor(ids[start:stop], dtype=torch.long)


def _load_cached_validation(checkpoint, cache_dir=None):
    directory = Path(checkpoint["cache_dir"] if cache_dir is None else cache_dir)
    path = directory / "vectors.pt"
    payload = _load_payload(path, checkpoint["cache_identity"])
    if payload is None:
        raise ValueError("The vector cache is invalid or does not match the checkpoint")
    features, row_ids = payload["features"], payload["row_ids"]
    if features.shape[1] != checkpoint["config"]["input_size"]:
        raise ValueError("The cached representation does not match the head input size")
    indices = checkpoint["validation_ids"]
    expected = _validation_ids(len(features), checkpoint["k"], checkpoint["fold"],
                               checkpoint["seed"])
    if not torch.equal(indices, expected):
        raise ValueError("The checkpoint validation rows do not belong to its outer fold")
    if not torch.equal(row_ids[indices], checkpoint["validation_row_ids"]):
        raise ValueError("Original validation row IDs do not match the checkpoint")
    return payload, indices


def _read_inputs(path):
    path = Path(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input must contain a non-empty JSON list or JSONL sequence")
    result = []
    for index, row in enumerate(rows):
        if (not isinstance(row, dict)
                or not all(isinstance(row.get(key), str) for key in ("premise", "hypothesis"))):
            raise ValueError(f"Input row {index} needs string premise and hypothesis fields")
        label = row.get("label")
        if label is not None and (type(label) is not int or label not in (0, 1, 2)):
            raise ValueError(f"Input row {index} label must be 0, 1, 2, or null")
        result.append({"row_id": row.get("row_id", index), "premise": row["premise"],
                       "hypothesis": row["hypothesis"], "label": label})
    return result


def predict(checkpoint_path, *, device=None, batch_size=512, extract_batch_size=16,
            input_path=None, cache_dir=None):
    """Return JSON-ready predictions and classification metrics."""
    if batch_size < 1 or extract_batch_size < 1:
        raise ValueError("Prediction and extraction batch sizes must be positive")
    device = device or default_device()
    head, checkpoint = load_head(checkpoint_path, device=device)
    if input_path is None:
        payload, indices = _load_cached_validation(checkpoint, cache_dir)
        result = predict_vectors(head, payload["features"], device=device,
                                 batch_size=batch_size, labels=payload["labels"],
                                 indices=indices)
        rows = [{"row_id": int(payload["row_ids"][index]),
                 "label": int(payload["labels"][index])} for index in indices.tolist()]
    else:
        # Importing and loading the backbone are unnecessary for cached rows.
        from .classifier_training_nli import ClassifierTraining

        rows = _read_inputs(input_path)
        representation = checkpoint["representation"]
        classifier = ClassifierTraining(
            device=device, model_name=representation["model_name"],
            use_bf16=representation["dtype"] == "torch.bfloat16",
            load_backbone=False,
        )
        if classifier.representation_config() != representation:
            raise ValueError("Current extraction code/config differs from the saved representation")
        pairs = [(row["premise"], row["hypothesis"]) for row in rows]
        try:
            features = classifier._build_vector_matrix(pairs, extract_batch_size)
        finally:
            classifier.release_backbone()
        labels = (torch.tensor([row["label"] for row in rows], dtype=torch.long)
                  if all(row["label"] is not None for row in rows) else None)
        result = predict_vectors(head, features, device=device, batch_size=batch_size,
                                 labels=labels)

    predictions = []
    for index, row in enumerate(rows):
        prediction = {"row_id": row["row_id"],
                      "predicted_label": int(result["predicted_labels"][index]),
                      "probabilities": result["probabilities"][index].tolist()}
        if row.get("label") is not None:
            prediction["label"] = row["label"]
        if input_path is not None:
            prediction.update(premise=row["premise"], hypothesis=row["hypothesis"])
        predictions.append(prediction)
    return {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "seed": checkpoint["seed"], "fold": checkpoint["fold"],
        "input_path": str(Path(input_path).resolve()) if input_path is not None else None,
        "label_mapping": checkpoint["label_mapping"],
        "metrics": {key: result[key] for key in ("loss", "accuracy", "macro_f1")},
        "device": str(torch.device(device)),
        "predictions": predictions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default=None, help="Default: CUDA, then MPS, then CPU")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--extract_batch_size", type=int, default=16)
    parser.add_argument("--input_path", type=Path, default=None,
                        help="New JSON/JSONL premise-hypothesis pairs; default: saved validation rows")
    parser.add_argument("--cache_dir", type=Path, default=None,
                        help="Exact cache directory containing vectors.pt, if moved")
    parser.add_argument("--output_path", type=Path, default=None)
    args = parser.parse_args()
    try:
        result = predict(args.checkpoint, device=args.device, batch_size=args.batch_size,
                         extract_batch_size=args.extract_batch_size,
                         input_path=args.input_path, cache_dir=args.cache_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    output = args.output_path or args.checkpoint.parent / (
        "predictions.json" if args.input_path is None else f"{args.input_path.stem}_predictions.json")
    _atomic_save(result, output, as_json=True)
    print(f"seed={result['seed']} fold={result['fold']} n={len(result['predictions'])}")
    print("Metrics:", result["metrics"])
    print("Predictions:", output)
