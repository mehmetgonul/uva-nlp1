"""Train and evaluate one SNLI fold's MLP on a frozen Qwen LoRA adapter."""
import argparse
import csv
import gzip
import hashlib
import json
import pickle
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .classifier_head import LABEL_MAPPING, load_head, predict_vectors, train_fold
from .classifier_training_nli import ClassifierTraining, MODEL_IDS
from .data_nli import load_snli_pairs
from zero_one_shot.formatting import format_nli
from zero_one_shot.prompts import build_instruction


class AdapterFeatures(ClassifierTraining):
    def __init__(self, path):
        self.adapter = path
        super().__init__("cuda", "qwen-0.5b-base", load_backbone=False)

    def _load_tokenizer_and_model(self):
        mid = MODEL_IDS[self.model_name]
        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16)
        adapted = PeftModel.from_pretrained(base, self.adapter)
        self.model = adapted.get_base_model().model.requires_grad_(False).to(self.device).eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def representation_config(self):
        config = super().representation_config()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            config[name] = hashlib.sha256((self.adapter / name).read_bytes()).hexdigest()
        return config


def evaluate(root, fold):
    output = root / f"results/fold-{fold}"
    output.mkdir(parents=True, exist_ok=True)
    model = AdapterFeatures(root / f"adapter-{fold}")
    pairs, row_ids = load_snli_pairs()
    cache = model.prepare_vector_cache(pairs, row_ids=row_ids, cache_root=root / "vectors")
    summary = train_fold(cache, fold, output_dir=output, device="cuda")
    head, checkpoint = load_head(summary["checkpoint_path"], device="cuda")
    metrics = []

    with gzip.open(output / "predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "format", "head_fold", "eval_fold", "row_id", "label", "predicted_label"])

        def score(dataset, fmt, eval_fold, ids, gold, features):
            pred = predict_vectors(head, features, device="cuda", batch_size=512)["predicted_labels"]
            writer.writerows((dataset, fmt, fold, eval_fold, i, y, p)
                             for i, y, p in zip(ids, gold.tolist(), pred.tolist(), strict=True))
            matrix = torch.bincount(3 * gold + pred, minlength=9).reshape(3, 3)
            hits = matrix.diag()
            support, counts = matrix.sum(1), matrix.sum(0)
            f1 = 2 * hits.double() / (support + counts).clamp_min(1)
            for i, label in LABEL_MAPPING.items():
                metrics.append(dict(dataset=dataset, format=fmt, seed=42, head_fold=fold,
                    eval_fold=eval_fold, epoch=checkpoint["best_epoch"], n=len(ids), label=label,
                    accuracy=hits.sum().item()/len(ids), macro_f1=f1.mean().item(),
                    support=int(support[i]), hits=int(hits[i]), misses=int(support[i]-hits[i]),
                    predicted=int(counts[i]), predicted_fraction=int(counts[i])/len(ids),
                    precision=int(hits[i])/max(1,int(counts[i])), recall=int(hits[i])/int(support[i])))

        valid = checkpoint["validation_ids"]
        score("SNLI", "text", fold, checkpoint["validation_row_ids"].tolist(),
              cache["labels"][valid], cache["features"][valid])

        rows = [json.loads(line) for line in (root / f"para-{fold}.jsonl").read_text().splitlines()]
        idx = torch.tensor([r["dataset_index"] for r in rows])
        ids = [r["row_id"] for r in rows]
        gold = torch.tensor([r["label"] for r in rows])
        assert set(idx.tolist()) <= set(valid.tolist()) and cache["row_ids"][idx].tolist() == ids
        assert torch.equal(cache["labels"][idx], gold)
        score("SNLI paraphrase", "original", fold, ids, gold, cache["features"][idx])
        features = model._build_vector_matrix([(r["premise"], r["hypothesis"]) for r in rows], 16)
        score("SNLI paraphrase", "paraphrased", fold, ids, gold, features)

        reference = json.loads((root / "reference.json").read_text())["folds"]
        for fmt in ("text", "trees"):
            folds, = pickle.loads((root / f"{fmt}.pkl").read_bytes())
            for k, ids in enumerate(reference):
                block = folds[k]
                assert ids == [block["snli_row_ids"][i] for i in block["validation_ids"]]
                statements, labels = zip(*block["validation"])
                prompts = [format_nli(model.tokenizer, model.model_name, build_instruction("completion", []),
                                      s, prompt="completion") for s in statements]
                tokens = model.tokenizer(prompts, padding=False, add_special_tokens=False)["input_ids"]
                model._prepare_prefix_cache(model._shared_token_prefix(tokens))
                features = torch.cat([model._extract_batch_vectors_cached({"input_ids": tokens[i:i+16]})
                                      for i in range(0, len(tokens), 16)])
                score("MultiNLI validation_mismatched", fmt, k, ids, torch.tensor(labels).long(), features)

    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metrics[0])
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    evaluate(args.root.resolve(), args.fold)
