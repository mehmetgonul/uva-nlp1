TASK_INSTRUCTIONS = """
You are given two statements; a premise and a hypothesis. Each class is assigned its own letter.
Assume the premise is true.
Output the one you think is the case. Respond with one letter exactly: A, B, or C. Do not include an explanation.

A = entailment: given the premise, the hypothesis must be TRUE
B = neutral: given the premise, the hypothesis could be true or false.
C = contradiction: given the premise, the hypothesis must be FALSE
"""

STATEMENT_PROMPT = """
Statement:
Premise: {}
Hypothesis: {}
"""

TASK_PROMPT = TASK_INSTRUCTIONS + STATEMENT_PROMPT

# Format with (premise, hypothesis, answer letter) for each example,
# followed by the target premise and hypothesis. Counts are total examples.
FEW_SHOT_PROMPTS = {
    num_examples: TASK_INSTRUCTIONS
    + "\nHere are some examples:\n\n"
    + "\n".join(
        f"Example {i}:\nPremise: {{}}\nHypothesis: {{}}\nAnswer: {{}}\n"
        for i in range(1, num_examples + 1)
    )
    + STATEMENT_PROMPT
    for num_examples in (1, 2, 3)
}
