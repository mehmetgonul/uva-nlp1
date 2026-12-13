## HOOK
If two statements were put infront where in one it was told that prople are on bikes and in the other people were sleeping, one can easily detect the contradiction there. This is not as easy for the neural langauge models. Why might that be? In this blog post we attempt to understand the results we got from these models and explore how we can improve the performance.


## Dataset
For our experiments we decided to use the Stanford Natural Language Inference Dataset[1] (SNLI), which contains around 570.000 examples we could train on. The structure of the dataset is simple, it consists of pairs of statements, one callejd the premise and one called the hypothesis. These pairs also come with manually assigned labels based on their relationship either entailment, contradiction or neutral. A premise entails a hypothesis when a person reading the premise would typically conclude that the hypothesis is true. For example “a man is playing the guitar” entails “a man is playing an instrument”. A contradiction is the exact opposite, the hypothesis would be interpreted as untrue, and neutral is the result of lack of information. For example “a man is playing the guitar” and “the sun is shining” are statements that can be true or false independent of each other, therefore their relationship is neutral.


## LSTM
![LSTM Variants Tested](resources/lstm_comparison.png)
For the LSTM example we focused on three models. Other than the base LSTM we also trained a bidirectional LSTM and a new variant we wanted to experiment with. The bidirectional LSTM (biLSTM) works as given in the figure above. Two different LSTMs start reading the sequence where one starts from the beginning and the other starts from the end. After the sequence is processed in both ways, the final hidden states produced by both LSTMs are concatenated. This is expected to give a richer representation as when LSTMs are processing sequences, they can forget eariler information. By going both ways, both the information about both the start and the end can be preserved. Therefore it can be expected for the bidirectional LSTM to perform better.

The other LSTM variation combines two different ideas. First is that LSTMs can spontaneously develop meta-learning capabilities. In other words they can to learn to learn. The intuitive explanation for this is that as LSTMs are recurrent, as they are updating the hidden states they also learn how to better update the hidden states. The second design choice is motivated from the observation that passing the same sequence twice to large linear recurrent models improved performance. In this setup models first processed the sequence and in the second time they knew what part to focus and preserve in the hidden state. In the diagram is addressed as JRT (Just Read Twice).

To make this applicable to our setup we had to train the model with two passes over the sequence as our model is not trained to length generalize. Combining these two intuitions, we took the initial setup of the LSTM and instead had sequences be processed twice. The hypothesis on this was for LSTMs to also to meta learn the setup and generalize to OOD domains better. The results contradicted this hypothesis and we saw worse performance. We currently do not have a further explanation on why that may be. The biLSTM variant it is possible to improve the models performance by modifying the training recepie. This is consistent with the past results obtained in

| Model | SNLI cross-validation accuracy (%) | MultiNLI text accuracy (%) | MultiNLI parses accuracy (%) |
|---|---:|---:|---:|
| LSTM | 76.53 ± 0.20 | 49.12 ± 1.18 | 35.04 ± 1.70 |
| BiLSTM | 78.10 ± 0.30 | 51.25 ± 0.99 | 35.14 ± 1.92 |
| JRT LSTM | 72.06 ± 0.19 | 46.84 ± 0.45 | 33.02 ± 1.76 |


## Attention, Qwen and LoRA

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

![LoRA attention mechanism](resources/lora_attention.png)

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

## Discussion and Conclusion

In the blog post we focused on the two of the model families we explored throghout the course. Initially, we explored the LSTMs, where we attempted to make certain changes to arhcitecture or agumented to data to cover the inherent weaknesses. While the BiLSTM was sucessful, the same cannot be said for the just read twice variant. The latter warrants further research. Moreover we saw a significant increase in the performance when using a transformers-based pretrained langauge model. 

## AI Disclosure

Throughout the course, we used AI for assistance in code writing and bug fixes. In this blog post, it is used for grammer fixes and help in the tikz plot code. The AI tools are not used for any of the intellectual contribution.
