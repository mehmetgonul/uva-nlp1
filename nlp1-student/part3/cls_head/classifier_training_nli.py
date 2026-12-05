import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import version
import inspect
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModel,
    DynamicCache,
)
from zero_one_shot.formatting import format_nli
from zero_one_shot.prompts import TASK_INSTRUCTIONS, STATEMENT_PROMPT
from .classifier_head import default_device
from .data_nli import load_snli_pairs
from .vector_cache import DEFAULT_CACHE_ROOT, _atomic_save, load_or_create_vector_cache

MODEL_IDS = {
    "qwen-0.5b-base": "Qwen/Qwen2.5-0.5B",
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
}

class ClassifierTraining:
    def __init__(self, device: str, model_name: str, use_bf16: bool | None = None,
                 *, load_backbone=True):
        if model_name not in MODEL_IDS:
            raise ValueError(f"Model {model_name} not found")
        self.device = device
        self.model_name = model_name
        self.use_bf16 = (torch.device(device).type != "mps") if use_bf16 is None else use_bf16
        self.model = None
        self.tokenizer = None

        if load_backbone:
            self._load_tokenizer_and_model()
    
    def _load_tokenizer_and_model(self):
        # Load the tokenizer and model
        kwargs = {"torch_dtype": torch.bfloat16 if self.use_bf16 else torch.float32}
        mid = MODEL_IDS[self.model_name]

        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(mid, **kwargs)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.requires_grad_(False)
        self.model.to(self.device)
        self.model.eval()

    def release_backbone(self):
        """Keep the CPU vectors, releasing backbone and KV memory before head training."""
        for name in ("_prefix_kv_cache", "_prefix_cache_model", "_prefix_token_ids"):
            if hasattr(self, name):
                delattr(self, name)
        self.model = None
        self.tokenizer = None
        if torch.device(self.device).type == "cuda":
            torch.cuda.empty_cache()
        elif torch.device(self.device).type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def _tokenize(self, batch):
        texts = []

        for premise, hypothesis in zip(
            batch["premise"], batch["hypothesis"], strict=True
        ):
            statement = STATEMENT_PROMPT.format(
                premise, hypothesis
            ).strip()

            texts.append(format_nli(
                self.tokenizer,
                self.model_name,
                TASK_INSTRUCTIONS,
                statement,
            ))

        return self.tokenizer(
            texts,
            padding=False,
            truncation=False,
            add_special_tokens=False,
            return_attention_mask=True,
        )

    @torch.no_grad()
    def _prepare_prefix_cache(self, prefix_input_ids):
        """Cache a shared token prefix for continuation batches.

        Pass a non-empty, one-dimensional sequence of token IDs taken from the
        start of the fully formatted inputs. Repeated calls for the same prefix
        and frozen backbone reuse the existing state. Treat it as read-only;
        batch extraction must copy it before processing a continuation.
        """
        prefix_ids = torch.as_tensor(prefix_input_ids, dtype=torch.long)
        token_ids = tuple(prefix_ids.tolist())
        prefix_length = len(token_ids)

        self.model.eval()
        if (
            getattr(self, "_prefix_cache_model", None) is self.model
            and getattr(self, "_prefix_token_ids", None) == token_ids
            and self._prefix_kv_cache.get_seq_length() == prefix_length
        ):
            return

        input_ids = prefix_ids.detach().clone().to(self.device).unsqueeze(0)
        prefix_cache = DynamicCache()
        self.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            position_ids=torch.arange(
                prefix_length, device=input_ids.device
            ).unsqueeze(0),
            past_key_values=prefix_cache,
            use_cache=True,
            return_dict=True,
        )

        if prefix_cache.get_seq_length() != prefix_length:
            raise RuntimeError("The backbone did not populate the prefix KV cache")

        self._prefix_token_ids = token_ids
        self._prefix_kv_cache = prefix_cache
        self._prefix_cache_model = self.model

    @torch.no_grad()
    def _extract_batch_vectors(self, batch):
        """Return CPU last-token vectors without prefix KV reuse."""
        inputs = {"input_ids": batch["input_ids"]}
        if "attention_mask" in batch:
            inputs["attention_mask"] = batch["attention_mask"]
        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        inputs = {
            name: inputs[name].to(self.device)
            for name in ("input_ids", "attention_mask")
        }
        attention_mask = inputs["attention_mask"].bool()
        # Keep real-token positions consistent for both left and right padding.
        inputs["position_ids"] = inputs["attention_mask"].long().cumsum(dim=-1) - 1
        inputs["position_ids"].masked_fill_(~attention_mask, 0)

        self.model.eval()
        outputs = self.model(**inputs, use_cache=False, return_dict=True)

        hidden = outputs.last_hidden_state
        token_positions = torch.arange(attention_mask.shape[1], device=hidden.device)
        last_positions = token_positions.expand_as(attention_mask).masked_fill(
            ~attention_mask, -1
        ).amax(dim=-1)
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        vectors = hidden[rows, last_positions]
        return vectors.cpu()

    @torch.no_grad()
    def _extract_batch_vectors_cached(self, batch):
        """Return CPU last-token vectors using the prepared shared prefix.

        Inputs contain the complete formatted sequences, including the prefix.
        The original KV cache is not modified.
        """
        prefix_cache = getattr(self, "_prefix_kv_cache", None)
        prefix_tokens = getattr(self, "_prefix_token_ids", None)
        if (
            prefix_cache is None
            or not prefix_tokens
            or getattr(self, "_prefix_cache_model", None) is not self.model
        ):
            raise RuntimeError("Prepare a prefix cache for this backbone first")
        prefix_length = len(prefix_tokens)
        if prefix_cache.get_seq_length() != prefix_length:
            raise RuntimeError("The prefix KV cache has changed; prepare it again")
        inputs = {"input_ids": batch["input_ids"]}
        if "attention_mask" in batch:
            inputs["attention_mask"] = batch["attention_mask"]
        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        attention_mask = inputs["attention_mask"].bool()
        suffixes = []
        for row, mask in zip(inputs["input_ids"], attention_mask, strict=True):
            token_ids = row[mask].tolist()
            if tuple(token_ids[:prefix_length]) != prefix_tokens:
                raise ValueError("Every sequence must start with the prepared token prefix")
            if len(token_ids) == prefix_length:
                raise ValueError("Every sequence must contain tokens after the prefix")
            suffixes.append(token_ids[prefix_length:])

        suffix_inputs = self.tokenizer.pad(
            {"input_ids": suffixes},
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = suffix_inputs["input_ids"].to(self.device)
        suffix_mask = suffix_inputs["attention_mask"].to(self.device)
        batch_size = input_ids.shape[0]
        full_mask = torch.cat(
            [suffix_mask.new_ones((batch_size, prefix_length)), suffix_mask], dim=-1
        )
        position_ids = full_mask.long().cumsum(dim=-1)[:, prefix_length:] - 1
        position_ids.masked_fill_(~suffix_mask.bool(), 0)

        batch_cache = deepcopy(prefix_cache)
        if batch_size > 1:
            batch_cache.batch_repeat_interleave(batch_size)

        self.model.eval()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=full_mask,
            position_ids=position_ids,
            past_key_values=batch_cache,
            use_cache=True,
            return_dict=True,
        )

        hidden = outputs.last_hidden_state
        token_positions = torch.arange(suffix_mask.shape[1], device=hidden.device)
        last_positions = token_positions.expand_as(suffix_mask).masked_fill(
            ~suffix_mask.bool(), -1
        ).amax(dim=-1)
        rows = torch.arange(batch_size, device=hidden.device)
        vectors = hidden[rows, last_positions]
        return vectors.cpu()

    @staticmethod
    def _shared_token_prefix(rows, initial=None):
        """Find an exact token prefix while leaving at least one suffix token."""
        prefix = list(rows[0] if initial is None else initial)
        for row in rows:
            limit = min(len(prefix), max(0, len(row) - 1))
            length = 0
            while length < limit and prefix[length] == row[length]:
                length += 1
            prefix = prefix[:length]
        return prefix

    def _build_vector_matrix(self, pairs, batch_size):
        if self.model is None:
            self._load_tokenizer_and_model()
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError("Vector extraction requires a completely frozen backbone")
        for name in ("_prefix_kv_cache", "_prefix_cache_model", "_prefix_token_ids"):
            if hasattr(self, name):
                delattr(self, name)

        def tokenize_rows(rows):
            return self._tokenize({
                "premise": [row[0] for row in rows],
                "hypothesis": [row[1] for row in rows],
            })

        # A small probe usually finds the complete instruction prefix. If a
        # later batch disagrees at a tokenizer boundary, shorten it safely.
        probe = tokenize_rows(pairs[:32])
        prefix = self._shared_token_prefix(probe["input_ids"])
        if prefix:
            self._prepare_prefix_cache(prefix)
        features = None
        for start in range(0, len(pairs), batch_size):
            rows = pairs[start:start + batch_size]
            tokens = tokenize_rows(rows)
            if prefix:
                shared = self._shared_token_prefix(tokens["input_ids"], initial=prefix)
                if shared != prefix:
                    prefix = shared
                    if prefix:
                        self._prepare_prefix_cache(prefix)
            if prefix:
                vectors = self._extract_batch_vectors_cached(tokens)
            else:
                vectors = self._extract_batch_vectors(tokens)

            if features is None:
                features = torch.empty((len(pairs), vectors.shape[1]), dtype=vectors.dtype)
            features[start:start + len(rows)] = vectors

        return features

    def representation_config(self):
        """Describe the exact frozen representation used by caches and checkpoints."""
        code = "\n".join(inspect.getsource(function) for function in (
            format_nli, self._load_tokenizer_and_model, self._tokenize,
            self._shared_token_prefix, self._build_vector_matrix, self._prepare_prefix_cache,
            self._extract_batch_vectors, self._extract_batch_vectors_cached,
        ))
        return {
            "model_name": self.model_name,
            "model_id": MODEL_IDS[self.model_name],
            "dtype": str(torch.bfloat16 if self.use_bf16 else torch.float32),
            "instructions": TASK_INSTRUCTIONS,
            "statement_template": STATEMENT_PROMPT,
            "pooling": "final_hidden_state_last_non_padding_token",
            "input_code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "torch_version": str(torch.__version__),
            "transformers_version": version("transformers"),
        }

    def prepare_vector_cache(self, pairs, *, row_ids=None, batch_size=16, k=5,
                             seed=42, cache_root=None):
        """Reuse a matching cache within this seed without loading the backbone."""
        if batch_size < 1:
            raise ValueError("Extraction batch size must be positive")
        return load_or_create_vector_cache(
            pairs, list(range(len(pairs))) if row_ids is None else row_ids,
            self.representation_config(), lambda: self._build_vector_matrix(pairs, batch_size),
            cache_root=cache_root, k=k, seed=seed,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SNLI classification heads on cached frozen-model vectors.")
    parser.add_argument("--cache_only", action="store_true", help="Prepare or reuse vectors without training")
    parser.add_argument("--model_name", choices=list(MODEL_IDS), default="qwen-0.5b-base")
    parser.add_argument("--device", default=default_device(), help="Default: CUDA, then MPS, then CPU")
    parser.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=None,
                        help="Default: FP32 on MPS, BF16 elsewhere; use --no-use_bf16 for FP32")
    parser.add_argument("--extract_batch_size", type=int, default=16)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--fold", type=int, default=None, help="Train one fold; default trains all folds")
    parser.add_argument("--output_dir", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_train_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    args = parser.parse_args()
    if args.extract_batch_size < 1 or args.k < 2:
        parser.error("Batch size must be positive and k must be at least 2")
    if args.fold is not None and not 0 <= args.fold < args.k:
        parser.error("fold must be between zero and k - 1")
    if not args.cache_only:
        if min(args.hidden_size, args.num_train_epochs, args.batch_size, args.eval_batch_size) < 1:
            parser.error("Head sizes, epochs and batch sizes must be positive")
        if not 0 <= args.dropout < 1:
            parser.error("dropout must be in [0, 1)")
        if not 0 < args.learning_rate < float("inf") or not 0 <= args.weight_decay < float("inf"):
            parser.error("learning_rate must be positive and weight_decay non-negative and finite")

    pairs, row_ids = load_snli_pairs()
    classifier = ClassifierTraining(device=args.device, model_name=args.model_name,
                                    use_bf16=args.use_bf16, load_backbone=False)
    cache = classifier.prepare_vector_cache(pairs, row_ids=row_ids,
                                             batch_size=args.extract_batch_size,
                                             k=args.k, seed=args.seed,
                                             cache_root=args.cache_dir)
    print("Loaded existing cache" if cache["cache_hit"] else "Created vector cache")
    print("Cache:", cache["cache_dir"])
    print("Vectors:", tuple(cache["features"].shape), cache["features"].dtype)
    classifier.release_backbone()

    if not args.cache_only:
        from .classifier_head import train_fold

        folds = list(range(args.k)) if args.fold is None else [args.fold]
        summaries = []
        for fold in folds:
            summary = train_fold(
                cache, fold, output_dir=args.output_dir, device=args.device,
                hidden_size=args.hidden_size, dropout=args.dropout,
                learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                num_train_epochs=args.num_train_epochs, batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
            )
            summaries.append(summary)
            print(f"fold={fold} accuracy={summary['metrics']['accuracy']:.4f} "
                  f"macro_f1={summary['metrics']['macro_f1']:.4f} "
                  f"checkpoint={summary['checkpoint_path']}")

        aggregate = {}
        for metric in ("accuracy", "macro_f1"):
            values = torch.tensor([result["metrics"][metric] for result in summaries], dtype=torch.float64)
            aggregate[f"{metric}_mean"] = values.mean().item()
            aggregate[f"{metric}_std_across_folds"] = values.std().item() if len(values) > 1 else None
        report = {
            "seed": args.seed, "k": args.k, "folds": summaries,
            "cache_dir": str(cache["cache_dir"]), "cache_identity": cache["metadata"]["identity"],
            "metrics": aggregate,
        }
        name = "summary.json" if args.fold is None else f"summary-fold-{args.fold}.json"
        destination = args.output_dir / args.model_name / f"seed-{args.seed}" / name
        _atomic_save(report, destination, as_json=True)
        print("Summary:", destination)
