## More training is not always better, or is it?

Our first assumption with the Qwen model was that we should go with the Instruct variant. Obviously it's trained for longer and understands intent much better. *It must be better for our task, right...? right?*

**Well it was not.** And the truth was slightly more complicated.

We evaluated three variants. Qwen-Base with a prompt tuned for completion task, and the Instruct variant with both completion and chat tuned prompt.

| Model | Zero-shot accuracy | Macro-F1 |
| ----- | ----: | ----: |
| Qwen Base (completion) | **53.83%** | **43.94%** |
| Qwen Instruct (chat) | 44.50% | 36.55% |
| Qwen Instruct (completion) | 39.74% | 29.19% |

As expected Qwen-Instruct performed better when the prompt was tuned for chatting, but the interesting part remained.

### Why is the model that's trained for longer worse than its earlier checkpoint?

One explanation is that the task itself restricts the model to answering with one token only. We give the model the premise and hypothesis and an unfinished answer.

> **Premise:** A man is playing a guitar.
>
> **Hypothesis:** A person is playing an instrument.
>
> **Answer:**

This pattern is closer to an autoregressive objective, than to what one might expect in the post-training part for the Instruct variant. And this might be the answer to why Base performed better, but digging deeper we find another interesting result.

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Qwen Base (completion) | **71.0%** | 0.4% | 28.6% |
| Qwen Instruct (chat) | **79.3%** | 3.4% | 17.3% |
| Qwen Instruct (completion) | 14.7% | **85.3%** | 0.0% |

Depending on the prompt the class that the model favoured the most changed significantly. To us it was very interesting to see that the prompt played such an important role.

Even among the same model family the Instruct variant with the same prompt as the base model completely changed its favourite class. This shows just how important prompt turning is.

It is totally possible that we got better performance with Qwen-Base because for this specific model we wrote a better prompt, completely by chance.

I would even argue that for such a simple task we could get both Qwen-Base and Qwen-Instruct to outperform our current best performing Qwen-Base-LoRA if we optimized the prompts further.

> **The takeaway?** Search for better prompts before starting fine tuning.

## Is the model unable to speak?

During the experiments we observed that the model heavily favoured one of the output classes. We wanted to ask a simple question, *does the model hidden representation provide more information than what the LM heads tell us?*

To answer this, we replaced the last layer of the model with an MLP to classify the hidden state into the three distributive classes we were interested in. We basically went from

`Input → Qwen → LM Head → Vocabulary → A / B / C`

*to*

`Input → Qwen → MLP → Three class logits`

We evaluated this method on another dataset called MultiNLI. It was based on the original SNLI we've used so no class adaptation was needed.

The interesting part was that MultiNLI provided a parsed representation, called trees, of both premise and hypothesis giving us a great out of distribution test.

| Model | MultiNLI text accuracy | MultiNLI trees accuracy | Trees macro-F1 |
| ----- | ----: | ----: | ----: |
| Base | 44.12% | 36.96% | 28.53% |
| Base \+ MLP | 74.11% | **40.53%** | **38.98%** |
| Base \+ LoRA \+ Generation | **80.88%** | 37.11% | 26.24% |
| Base \+ LoRA \+ MLP | 80.56% | 35.56% | 22.32% |

On ordinary text, both LoRA-based approaches achieved considerably better results. But when we replaced sentences with their parse trees, **the ranking reversed.**

Looking at the distribution of predicted classes, for the trees test, gives us a clue as to why.

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Base | 24.5% | 0.0% | **75.5%** |
| Base \+ MLP | **42.5%** | 39.5% | 18.0% |
| Base \+ LoRA | 4.0% | 4.7% | **91.3%** |
| Base \+ LoRA \+ MLP | 2.7% | 1.5% | **95.8%** |

In the case of LoRA fine tuning, replacing the generative head with an MLP actually made the problem worse. On the other hand, adding an MLP to a base model makes it more balanced.

This is just one test, we reasoned we needed a bit more evaluation to state anything. So we run the same evaluation across 4 different settings.

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Base | **60.7%** | 0.4% | 38.9% |
| Base \+ MLP | **36.0%** | 35.7% | 28.2% |
| Base \+ LoRA | 27.3% | 24.6% | **48.1%** |
| Base \+ LoRA \+ MLP | 27.2% | 23.7% | **49.1%** |

*Average predicted class distribution across all four evaluation settings, weighted equally.*

These tests gave us more context and pointed us at the conclusion. **We suspect that any form of additional fine-tuning of the model is what solves the imbalance problem.**

From the table one can see that the difference in class balance for LoRA before and after adding the MLP layer is negligible, almost zero. On the other hand the MLP layer to the base model already improved the imbalance problem.

This can suggest that, for the sake of class imbalance, the mechanism of fine tuning doesn't matter, as long as we do some kind of fine tuning the balance will stay in check.
