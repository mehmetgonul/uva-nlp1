import argparse
import json
from pathlib import Path
import pickle
import random


def _save_pickle(directory, fold, fold_data, row_ids, metadata):
    from part3.zero_one_shot.prompts import STATEMENT_PROMPT

    with (directory / "paraphrases.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    data = {
        "training": [(STATEMENT_PROMPT.format(premise, hypothesis).strip(), label)
                     for premise, hypothesis, label in fold_data["training"]],
        "validation": [(STATEMENT_PROMPT.format(row["premise"], row["hypothesis"]).strip(),
                        row["label"]) for row in rows],
        "training_ids": fold_data["training_ids"],
        "validation_ids": [row["dataset_index"] for row in rows],
        "snli_row_ids": row_ids, "paraphrases": rows, "metadata": metadata,
    }
    temporary_path = directory / "paraphrases.pkl.tmp"
    with temporary_path.open("wb") as stream:
        pickle.dump([{fold: data}], stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(directory / "paraphrases.pkl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, choices=range(5), default=None,
                        help="Generate one fold; default generates all five")
    parser.add_argument("--output_dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--lex_diversity", type=int, choices=range(0, 101, 20), default=40)
    parser.add_argument("--order_diversity", type=int, choices=range(0, 101, 20), default=20)
    parser.add_argument("--top_p", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Use batched BF16 generation and resumable chunks when greater than one")
    parser.add_argument("--model_path", default="kalpeshk2011/dipper-paraphraser-xxl")
    parser.add_argument("--tokenizer_path", default="google/t5-v1_1-xxl")
    parser.add_argument("--cpu_encoder_blocks", type=int, default=0,
                        help="Offload encoder blocks for batched generation on a shared GPU")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    from part3.cls_head.data_nli import load_snli_pairs
    from part3.fine_tuning.data_nli import cross_validation_split

    pairs, row_ids = load_snli_pairs()
    folds = cross_validation_split(pairs, k=5, seed=args.seed)
    selected_folds = range(5) if args.fold is None else [args.fold]
    paraphraser = None

    for fold in selected_folds:
        fold_seed = (args.seed + fold) % (2 ** 32)
        indices = list(folds[fold]["validation_ids"])
        random.Random(fold_seed).shuffle(indices)
        count = len(indices) // 10
        groups = {"premise": indices[:count], "hypothesis": indices[count:2 * count]}
        directory = args.output_dir / f"seed-{args.seed}" / f"fold-{fold}"
        output_path = directory / "paraphrases.jsonl"
        metadata_path = directory / "metadata.json"
        metadata = {
            "dataset": "stanfordnlp/snli", "split": "train", "k": 5,
            "seed": args.seed, "fold": fold, "fold_seed": fold_seed,
            "validation_size": len(indices), "fraction_per_field": 0.1,
            "num_premise": count, "num_hypothesis": count,
            "model": "kalpeshk2011/dipper-paraphraser-xxl",
            "lex_diversity": args.lex_diversity, "order_diversity": args.order_diversity,
            "top_p": args.top_p, "top_k": args.top_k,
            "max_length": args.max_length, "do_sample": args.do_sample,
        }
        if args.batch_size > 1:
            metadata.update(batch_size=args.batch_size, dtype="bfloat16",
                            model_path=args.model_path, tokenizer_path=args.tokenizer_path,
                            batch_seed_rule="fold_seed * 1000000 + batch_start")
        if output_path.exists() and metadata_path.exists():
            if json.loads(metadata_path.read_text()) != metadata:
                raise ValueError(f"Different settings already saved in {directory}; choose another --output_dir")
            if not (directory / "paraphrases.pkl").exists():
                _save_pickle(directory, fold, folds[fold], row_ids, metadata)
            print(f"Reusing fold {fold}: {directory} (JSONL and PKL)", flush=True)
            continue

        if args.batch_size > 1:
            from part3.paraphrase.batch_dipper import BatchDipper, write_batches

            directory.mkdir(parents=True, exist_ok=True)
            settings = directory / "batch-settings.json"
            if settings.exists() and json.loads(settings.read_text()) != metadata:
                raise ValueError(f"Different batch settings in {directory}; choose another --output_dir")
            settings.write_text(json.dumps(metadata, indent=2) + "\n")
            if paraphraser is None:
                paraphraser = BatchDipper(args.model_path, args.tokenizer_path, args.cpu_encoder_blocks)
            items = [(field, index) for field, ids in groups.items() for index in ids]
            write_batches(directory, items, pairs, row_ids, args, fold_seed, paraphraser)
            _save_pickle(directory, fold, folds[fold], row_ids, metadata)
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"Saved fold {fold}: {directory}", flush=True)
            continue

        if paraphraser is None:
            from part3.utils.paraphrase import DipperParaphraser

            paraphraser = DipperParaphraser()

        # Reset generation for each fold so --fold N agrees with an all-fold run.
        from transformers import set_seed

        set_seed(fold_seed)
        directory.mkdir(parents=True, exist_ok=True)
        metadata_path.unlink(missing_ok=True)
        temporary_path = directory / "paraphrases.jsonl.tmp"
        print(f"Fold {fold}: {count} premise and {count} hypothesis rewrites", flush=True)
        completed = 0
        with temporary_path.open("w", encoding="utf-8") as stream:
            for field, selected_ids in groups.items():
                for index in selected_ids:
                    premise, hypothesis, label = pairs[index]
                    original = premise if field == "premise" else hypothesis
                    rewritten = paraphraser.paraphrase(
                        original, lex_diversity=args.lex_diversity,
                        order_diversity=args.order_diversity, do_sample=args.do_sample,
                        top_p=args.top_p, top_k=args.top_k, max_length=args.max_length,
                    ).strip()
                    if not rewritten:
                        raise ValueError(f"Empty {field} paraphrase for SNLI row {row_ids[index]}")
                    row = {
                        "row_id": int(row_ids[index]), "dataset_index": int(index),
                        "original_premise": premise, "original_hypothesis": hypothesis,
                        "premise": rewritten if field == "premise" else premise,
                        "hypothesis": rewritten if field == "hypothesis" else hypothesis,
                        "label": int(label), "paraphrased_field": field,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    completed += 1
                    if completed % 100 == 0:
                        print(f"Fold {fold}: {completed}/{2 * count}", flush=True)

        temporary_path.replace(output_path)
        _save_pickle(directory, fold, folds[fold], row_ids, metadata)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved fold {fold}: {directory} (JSONL and PKL)", flush=True)


if __name__ == "__main__":
    main()
