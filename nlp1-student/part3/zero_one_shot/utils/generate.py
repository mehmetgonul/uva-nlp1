# Import relevant packages
import torch
import pickle
import argparse
from math import isfinite
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from tqdm import tqdm

if __package__:
    from ..formatting import MAX_NEW_TOKENS, format_nli, parse_generated_string
else:  # Direct invocation from the command line.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from part3.zero_one_shot.formatting import MAX_NEW_TOKENS, format_nli, parse_generated_string

MODEL_IDS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-0.5b-instruct-ft-lora": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen-0.5b-base-ft-lora": "Qwen/Qwen2.5-0.5B",
    "qwen-0.5b-base": "Qwen/Qwen2.5-0.5B",
    "olmicro-450m-base": "allenai/olmicro-450m-base",
}
BATCH_SIZE = 16


class Generation:
    def __init__(self, model_name: str, device: str, max_new_tokens: int = MAX_NEW_TOKENS,
                 use_bf16: bool = True, adapter_path: Path | None = None, prompt: str | None = None):
        self.prompt = prompt
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        model_id = MODEL_IDS[model_name]
        checkpoint = {}
        if model_name == "olmicro-450m-base":
            # Ai2 ships the model implementation in this checkpoint.
            checkpoint = {
                "revision": "24b0186980af347b9bad0ffc5b43363fef50892b",
                "trust_remote_code": True,
            }
        tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_id, **checkpoint)
        dtype = torch.bfloat16 if use_bf16 and device == "cuda" else "auto"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **checkpoint)
        if adapter_path is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter_path))
        # Left-padding is required for correct batched generation with decoder-only LMs
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        
        self.tokenizer = tokenizer
        self.model = model.to(device).eval()

    def _prompt_ids(self, question: str, instruction: str) -> list:
        prompt = format_nli(self.tokenizer, self.model_name, instruction, question, prompt=self.prompt)
        return self.tokenizer.encode(prompt)

    def _inputs(self, question: str, instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

    def _batch_inputs(self, questions: list, instruction: str):
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        eos = self.model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        generated_tokens = []
        text_tokens = []
        for row in outputs[:, input_len:].tolist():
            end = next((i for i, token in enumerate(row) if token in stop_ids), len(row))
            # Keep the actual stop token in the record and discard subsequent batch padding.
            generated_tokens.append(row[:end + 1])
            text_tokens.append(row[:end])
        generated_strings = self.tokenizer.batch_decode(
            text_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str, instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                **self._gen_kw(),
            )
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(self, question: str, instruction: str, num_return_sequences: int = 1, seed: int = 42, 
                         temperature: float = 1.0, top_p: float = 1.0):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        torch.manual_seed(seed)
        set_seed(seed)

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs, input_ids.shape[-1]
        )
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temporary_path = Path(tmp) / path.name
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        temporary_path.replace(path)


if __name__ == "__main__":
    if not __package__:  # Also support launching this file directly.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from part3.zero_one_shot import FOLDS_PATH, RESULTS_DIR, SEED
    from part3.zero_one_shot.prompts import MAX_SHOTS, build_instruction, demonstration_order

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--adapter-fold", type=int, choices=range(5),
                        help="Use this SNLI LoRA adapter on every selected evaluation fold")
    parser.add_argument("--shots", type=int, default=0, choices=range(MAX_SHOTS + 1),
                      help="Total demonstrations per fold")
    parser.add_argument("--prompt", choices=["completion", "completion-alternative", "instruct"], default="completion")
    parser.add_argument("--temperature", type=float, help="Positive sampling temperature (default: greedy)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_name", type=str, default="qwen-0.5b-instruct", choices=list(MODEL_IDS))
    parser.add_argument("--input_path", type=Path, default=FOLDS_PATH)
    parser.add_argument("--output_path", type=Path, default=RESULTS_DIR / "predictions")
    args = parser.parse_args()
    if args.adapter_fold is not None:
        if not args.model_name.endswith("-ft-lora"):
            parser.error("--adapter-fold requires a LoRA model")
        args.output_path = args.output_path / f"adapter-{args.adapter_fold}"
    if args.prompt == "instruct" and "instruct" not in args.model_name:
        parser.error("--prompt instruct requires a Qwen Instruct model")
    args.output_path = args.output_path / args.prompt
    if args.temperature is not None:
        if not isfinite(args.temperature) or args.temperature <= 0:
            parser.error("--temperature must be finite and positive")
        args.output_path = args.output_path / f"temperature-{args.temperature}"

    set_seed(SEED)
    shots = args.shots

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    

    def fold_instruction(data, fold):
        examples = data["training"]
        order = data.get("demonstration_order")
        if order is None:
            order = demonstration_order(fold, len(examples))
        if len(order) < shots:
            raise ValueError(f"Fold {fold} has only {len(order)} demonstrations for {shots}-shot")

        manifest = []
        row_ids = data.get("snli_row_ids")
        for index in order:
            statement, label = examples[index]
            dataset_id = row_ids[data["training_ids"][index]] if row_ids is not None else None
            manifest.append({"dataset_id": dataset_id, "statement": statement, "label": label})
        if manifest:
            write_json(args.output_path / "demonstrations" / f"fold-{fold}.json", manifest)

        return build_instruction(args.prompt, manifest[:shots])

    args.output_path.mkdir(parents=True, exist_ok=True)

    def generate_predictions(gen, data, fold: int, instruction: str, batch_size: int):
        predictions = {}
        validation = data["validation"]
        row_ids = data.get("snli_row_ids")

        mode = "greedy" if args.temperature is None else f"T={args.temperature}"
        for start in tqdm(range(0, len(validation), batch_size), desc=f"fold {fold} {mode}"):
            batch = validation[start : start + batch_size]
            sentences = [s for s, _ in batch]
            labels = [l for _, l in batch]

            if args.temperature is None:
                tokens, generated_strings = gen.generate_greedy_batch(sentences, instruction)
            else:
                tokens, generated_strings = gen.generate_samples_batch(
                    sentences, instruction, seed=SEED + fold + start, temperature=args.temperature
                )

            for offset, (sentence, label, generated_string) in enumerate(
                zip(sentences, labels, generated_strings, strict=True)
            ):
                idx = start + offset
                dataset_id = row_ids[data["validation_ids"][idx]] if row_ids is not None else None
                predictions[idx] = {
                    "dataset_id": dataset_id,
                    "sentence": sentence,
                    "generated_string": generated_string,
                    "token_id": tokens[offset][0],
                    "token_ids": tokens[offset],
                    "predicted_label": parse_generated_string(generated_string),
                    "label": label,
                }

        write_json(args.output_path / f"{args.model_name}_{shots}-shot_{fold}.json", predictions)

    if "paraphrases" in args.input_path.parts:
        fold = int(args.input_path.parent.name)
        training = {"training": []}
        if shots:
            with FOLDS_PATH.open("rb") as f:
                training = pickle.load(f)[0][fold]
        runs = [(fold, {"validation": sets, "training_source": training})]
    else:
        folds = sets[0]
        runs = folds.items() if args.fold is None else [(args.fold, folds[args.fold])]

    gen = None
    for fold, data in tqdm(runs):
        instruction = fold_instruction(data.get("training_source", data), fold)
        if gen is None and args.model_name.endswith("-ft-lora"):
            adapters = Path(__file__).resolve().parents[2] / "fine_tuning" / "lora-models"
            adapter_fold = fold if args.adapter_fold is None else args.adapter_fold
            adapter = adapters / f"seed-{SEED}" / f"{args.model_name.removesuffix('-ft-lora')}-fold-{adapter_fold}" / "lora-adapter"
            if not adapter.is_dir():
                raise FileNotFoundError(f"Missing LoRA adapter for fold {fold}: {adapter}")
            gen = Generation(args.model_name, args.device, adapter_path=adapter, prompt=args.prompt)
        elif gen is None:
            gen = Generation(args.model_name, args.device, prompt=args.prompt)
        generate_predictions(gen, data, fold, instruction, batch_size=BATCH_SIZE)
        if args.model_name.endswith("-ft-lora") and args.adapter_fold is None:
            gen = None
