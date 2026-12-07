"""Batched DIPPER generation for independent SNLI sentences, with per-batch RNG."""
from pathlib import Path

import torch
from nltk.tokenize import sent_tokenize
from transformers import T5ForConditionalGeneration, T5Tokenizer, set_seed


class BatchDipper:
    def __init__(self, model_path, tokenizer_path, cpu_encoder_blocks=0):
        self.tokenizer = T5Tokenizer.from_pretrained(tokenizer_path)
        device_map = {"": "cuda"}
        if cpu_encoder_blocks:
            from transformers import T5Config

            layers = T5Config.from_pretrained(model_path).num_layers
            if not 0 <= cpu_encoder_blocks <= layers:
                raise ValueError(f"cpu_encoder_blocks must be between 0 and {layers}")
            device_map = dict.fromkeys(
                ["shared", "encoder.embed_tokens", "encoder.final_layer_norm", "decoder", "lm_head"], 0
            )
            device_map.update({f"encoder.block.{i}": "cpu" if i < cpu_encoder_blocks else 0
                               for i in range(layers)})
        self.model = T5ForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map=device_map
        ).eval()

    def rewrite(self, originals, args, seed):
        try:
            return self._generate(originals, args, seed)
        except torch.OutOfMemoryError:
            if len(originals) == 1:
                raise
        # Release the failed generation's traceback and KV cache before retrying.
        torch.cuda.empty_cache()
        mid = len(originals) // 2
        print(f"Retrying {len(originals)} inputs in smaller batches", flush=True)
        return (self.rewrite(originals[:mid], args, seed)
                + self.rewrite(originals[mid:], args, seed + mid))

    @torch.inference_mode()
    def _generate(self, originals, args, seed):
        set_seed(seed)
        sentences = [sent_tokenize(" ".join(text.split())) for text in originals]
        rewritten = [""] * len(originals)
        for start in range(0, max(map(len, sentences)), 3):
            prompts, positions = [], []
            for i, parts in enumerate(sentences):
                window = " ".join(parts[start:start + 3])
                if window:
                    prefix = f" {rewritten[i]}" if rewritten[i] else ""
                    prompts.append(f"lexical = {100 - args.lex_diversity}, order = "
                                   f"{100 - args.order_diversity}{prefix} <sent> {window} </sent>")
                    positions.append(i)
            inputs = self.tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
            outputs = self.model.generate(
                **inputs, do_sample=args.do_sample, top_p=args.top_p,
                top_k=args.top_k, max_length=args.max_length,
            )
            for i, text in zip(positions, self.tokenizer.batch_decode(outputs, skip_special_tokens=True), strict=True):
                rewritten[i] = (rewritten[i] + " " + text).strip()
        return rewritten


def write_batches(directory, items, pairs, row_ids, args, fold_seed, paraphraser):
    """Reuse completed batches only under the caller's identical generation settings."""
    import json
    from tempfile import NamedTemporaryFile

    parts = directory / "batches"
    parts.mkdir(exist_ok=True)
    for start in range(0, len(items), args.batch_size):
        batch = items[start:start + args.batch_size]
        path = parts / f"{start:06d}.jsonl"
        if path.exists():
            continue
        texts = [pairs[index][0 if field == "premise" else 1] for field, index in batch]
        generated = paraphraser.rewrite(texts, args, fold_seed * 1_000_000 + start)
        with NamedTemporaryFile("w", dir=parts, encoding="utf-8", delete=False) as stream:
            for (field, index), text in zip(batch, generated, strict=True):
                if not text:
                    raise ValueError(f"Empty {field} paraphrase for row {row_ids[index]}")
                premise, hypothesis, label = pairs[index]
                record = dict(row_id=int(row_ids[index]), dataset_index=int(index),
                              original_premise=premise, original_hypothesis=hypothesis,
                              premise=text if field == "premise" else premise,
                              hypothesis=text if field == "hypothesis" else hypothesis,
                              label=int(label), paraphrased_field=field)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        Path(stream.name).replace(path)
        if start % (args.batch_size * 16) == 0:
            print(f"{directory.name}: {start + len(batch)}/{len(items)}", flush=True)
    target = directory / "paraphrases.jsonl.tmp"
    with target.open("wb") as stream:
        for start in range(0, len(items), args.batch_size):
            stream.write((parts / f"{start:06d}.jsonl").read_bytes())
    target.replace(directory / "paraphrases.jsonl")
