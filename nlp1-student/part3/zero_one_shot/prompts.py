from random import Random

from . import SEED


INSTRUCT_TASK_INSTRUCTIONS = """You are given two statements; a premise and a hypothesis. Each class is assigned its own letter.
Assume the premise is true.
Output the one you think is the case. Respond with one letter exactly: A, B, or C. Do not include an explanation.

A = entailment: given the premise, the hypothesis must be TRUE
B = neutral: given the premise, the hypothesis could be true or false.
C = contradiction: given the premise, the hypothesis must be FALSE"""


TASK_INSTRUCTIONS = """Each item contains a premise, a hypothesis, and an answer. The premise is assumed to be true.

A = Entailment: The hypothesis must be true if the premise is true.
B = Neutral: The hypothesis could be true or false while the premise is true.
C = Contradiction: The hypothesis must be false if the premise is true.

The answer field contains exactly one letter: A, B, or C.
"""

TASK_INSTRUCTIONS_ALTERNATIVE = """
Premise/hypothesis pairs labeled with their logical relationship. Assume the premise is true.

A (Entailment): the hypothesis has to be true.
B (Neutral): the hypothesis might be true or false.
C (Contradiction): the hypothesis has to be false.

Each answer is exactly one letter: A, B, or C.
"""

STATEMENT_PROMPT = """
Statement:
Premise: {}
Hypothesis: {}
"""

MAX_SHOTS = 3


def build_instruction(prompt, demonstrations):
    if prompt == "instruct":
        parts = [INSTRUCT_TASK_INSTRUCTIONS]
        if demonstrations:
            parts.append("Here are some examples:")
    elif prompt == "completion-alternative":
        parts = [TASK_INSTRUCTIONS_ALTERNATIVE.strip()]
    else:
        parts = [TASK_INSTRUCTIONS.strip()]

    for index, example in enumerate(demonstrations, start=1):
        heading = f"Example {index}:" if prompt == "instruct" else "Example:"
        pair = example["statement"].removeprefix("Statement:\n")
        letter = "ABC"[example["label"]]
        parts.append(f"{heading}\n{pair}\nAnswer: {letter}")
    return "\n\n".join(parts)


def demonstration_order(fold, training_size):
    rng = Random(f"{SEED}/{fold}")
    return rng.sample(range(training_size), min(training_size, MAX_SHOTS))
