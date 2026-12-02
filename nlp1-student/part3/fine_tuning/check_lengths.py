from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from zero_one_shot.prompts import STATEMENT_PROMPT, TASK_INSTRUCTIONS

MAX_LENGTH = 256  # same truncation limit as the tutorial's fine_tuning.py

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ds = concatenate_datasets(list(load_dataset("stanfordnlp/snli").values()))  # train + validation + test

# longest premise + hypothesis combination (by characters)
x = max(ds, key=lambda x: len(x["premise"]) + len(x["hypothesis"]))

# full training text: system prompt + statement + answer, through the chat template
text = tok.apply_chat_template([
    {"role": "system", "content": TASK_INSTRUCTIONS.strip()},
    {"role": "user", "content": STATEMENT_PROMPT.format(x["premise"], x["hypothesis"]).strip() + "\nAnswer:"},
    {"role": "assistant", "content": "A"},
], tokenize=False)
n = len(tok(text)["input_ids"])

print(f"longest pair: {len(x['premise']) + len(x['hypothesis'])} chars")
print(f"full text: {len(text)} chars, {n} tokens (limit {MAX_LENGTH}) -> {'fits' if n <= MAX_LENGTH else 'TRUNCATED'}")
