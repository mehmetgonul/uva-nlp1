"""Model-specific SNLI input and target formatting for training and generation."""

MAX_NEW_TOKENS = 1


def parse_generated_string(generated_string: str) -> int:
    return {"A": 0, "B": 1, "C": 2}.get(generated_string.strip(), -1)


def format_nli(tokenizer, model_name, instruction, statement, answer=None, *, prompt=None):
    statement = statement.removeprefix("Statement:\n")
    question = f"Statement:\n{statement}\nAnswer:"
    if prompt is None:
        prompt = "completion" if model_name.removesuffix("-ft-lora").endswith("-base") else "instruct"
    if prompt in ("completion", "completion-alternative"):
        prompt = f"{instruction.strip()}\n\n{question}"
        return prompt if answer is None else f"{prompt} {answer}{tokenizer.eos_token}"

    messages = [
        {"role": "system", "content": instruction.strip()},
        {"role": "user", "content": question},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=answer is None
    )
