"""Model-specific SNLI input and target formatting for training and generation."""

def format_nli(tokenizer, model_name, instruction, statement, answer=None):
    statement = statement.removeprefix("Statement:\n")
    question = f"Statement:\n{statement}\nAnswer:"
    if model_name.removesuffix("-ft-lora").endswith("-base"):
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
