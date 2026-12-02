"""
Predict on the validation set of each cross-validation fold (same folds as Part 1 / fine_tuning_nli.py).
Mirrors how the tutorial's generate.py loads an adapter: base model + PeftModel.from_pretrained(base, adapter_path).

Run from part3/:
  python -m fine_tuning.predict_nli --fold 0                      # base model, 0-shot
  python -m fine_tuning.predict_nli --fold 0 --adapter_path fine_tuning/lora-models/seed-42/qwen-0.5b-instruct-fold-0/lora-adapter
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from fine_tuning.data_nli import snli_cross_validation_sets
from zero_one_shot.prompts import STATEMENT_PROMPT, TASK_INSTRUCTIONS

MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}
LETTER_TO_LABEL = {"A": 0, "B": 1, "C": 2}


def build_messages(premise: str, hypothesis: str) -> list[dict]:
    # Must match FineTuning._create_text_from_example in fine_tuning_nli.py (minus the assistant answer)
    return [
        {"role": "system", "content": TASK_INSTRUCTIONS.strip()},
        {"role": "user", "content": STATEMENT_PROMPT.format(premise, hypothesis).strip() + "\nAnswer:"},
    ]


def parse(s: str) -> int:
    s = s.strip()
    return LETTER_TO_LABEL.get(s[:1].upper(), -1) if s else -1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODELS))
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)  # must match the seed used for fine-tuning
    p.add_argument("--n", type=int, default=None, help="subsample the fold's validation set (None = all)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_path", default="fine_tuning/predictions")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"torch_dtype": torch.bfloat16} if device == "cuda" else {}
    mid = MODELS[args.model_name]

    model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
    if args.adapter_path:
        # Wraps the frozen base model and adds the trained A/B matrices on top
        model = PeftModel.from_pretrained(model, args.adapter_path)
        tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(mid)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # needed for batched generation with decoder-only models
    model.to(device).eval()

    data = snli_cross_validation_sets(k=args.k, seed=args.seed)[args.fold]["validation"][:args.n]

    results = []
    for i in tqdm(range(0, len(data), args.batch_size)):
        batch = data[i:i + args.batch_size]
        prompts = [tokenizer.apply_chat_template(build_messages(premise, hypothesis),
                                                 tokenize=False, add_generation_prompt=True) for premise, hypothesis, _ in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        gens = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (premise, hypothesis, label), g in zip(batch, gens):
            results.append({"premise": premise, "hypothesis": hypothesis, "label": label,
                            "generated_string": g, "predicted_label": parse(g)})

    acc = sum(r["predicted_label"] == r["label"] for r in results) / len(results)
    invalid = sum(r["predicted_label"] == -1 for r in results)
    print(f"fold={args.fold}  accuracy={acc:.4f}  invalid={invalid}/{len(results)}")

    out_dir = os.path.join(args.output_path, f"seed-{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{args.model_name}{'-ft-lora' if args.adapter_path else ''}_0-shot_{args.fold}"
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(results, f, indent=2)
