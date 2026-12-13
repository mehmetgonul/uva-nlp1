<style>
.table-scroll {
  overflow-x: auto;
}

.main-content .table-scroll table {
  display: table;
  width: 100%;
  font-size: 0.9rem;
}

.main-content table th,
.main-content table td {
  padding: 0.4rem 0.65rem;
}

.main-content table td {
  white-space: nowrap;
}
</style>

<span style="float: left; font: bold 5.5em/0.8 Georgia, serif; margin: 0.06em 0.08em 0 0;">H</span>ave you ever wondered what **a woman that is sitting on a bench looking at her phone** has to do with **a boy that eats chips**? We also haven't. But it turns out you get different answers depending on who you ask. An LSTM is certain that it is the woman who gave the chips to the boy (entailment), Qwen argues that the boy can't possibly be eating chips because the bench is occupied by the woman (contradiction), and the truth is they have nothing to do with one another (neutral). We experimented with different architectures and prompts to see which model can finally get this classification right.


## Datasets
For our experiments we decided to use the Stanford Natural Language Inference (SNLI) dataset (Bowman et al., 2015).
In addition to the SNLI dataset we later looked at performance on out of distribution data using paraphrasing and the Multi-Genre Natural Language Inference (MultiNLI) dataset (Williams et al., 2018).

### SNLI
The SNLI dataset contains around 570,000 examples we could use for our natural language inference task. The structure of the dataset is simple: it consists of pairs of statements, one called the premise and one called the hypothesis. These pairs also come with manually assigned labels based on their relationship as shown in the table below: 

<div class="table-scroll" markdown="1">

| Premise | Hypothesis | Label |
| ----- | ----- | ----- |
| Children smiling and waving at camera | There are children present | Entailment |
| Children smiling and waving at camera | They are smiling at their parents | Neutral |
| Children smiling and waving at camera | The kids are frowning| Contradiction |

</div>

A premise entails a hypothesis when a person reading the premise would typically conclude that the hypothesis is true. 
A contradiction is the exact opposite: the hypothesis would be interpreted as untrue. The neutral label is used when there is not enough information to draw a conclusion.

---

In addition, to see whether the models generalize well to different datasets we used the DIPPER paraphraser to rewrite parts of the SNLI dataset. 
In each fold, a random 10% of pairs had only the premise paraphrased, and another 10% had only the hypothesis paraphrased.

### MultiNLI 
The corpus is composed of 433,000 sentence pairs and is modeled on the SNLI dataset.
It differs in that it covers a range of genres of spoken and written text, and supports a cross-genre generalization evaluation.
The appeal of this dataset therefore was that the format was the same, but the content came from different domains.

--- 

Each sentence pair in the MultiNLI dataset also comes with an alternative representation - automatically generated parse trees. The parse trees add information about the syntax of the sentence, and are meant as input for tree structured models.

> **Premise example**  
> `Fun for adults and children.`
>
> **Premise parse tree example**  
> `(ROOT (S (VP (VB Fun) (PP (IN for) (NP (NNS adults) (CC and) (NNS children)))) (. .)))`




## LSTM
![LSTM Variants Tested](resources/lstm_comparison.png)
For the LSTM (Hochreiter & Schmidhuber, 1997) experiments we focused on three models. Other than the base LSTM we also trained a bidirectional LSTM and a new variant we wanted to experiment with. The bidirectional LSTM (biLSTM) (Graves & Schmidhuber, 2005) works as given in the figure above. Two different LSTMs start reading the sequence where one starts from the beginning and the other starts from the end. After the sequence is processed in both ways, the final hidden states produced by both LSTMs are concatenated. This is expected to give a richer representation: when processing long sequences, LSTMs can forget earlier information. By going both ways, the information about both the start and the end can be preserved. Therefore it can be expected for the bidirectional LSTM to perform better.

The other LSTM variation combines two different ideas. First is that LSTMs can spontaneously develop meta-learning capabilities (Hochreiter et al., 2001; J. X. Wang et al., 2018). In other words they can learn to learn. The intuitive explanation for this is that, because LSTMs are recurrent, while updating the hidden states they also learn how to update them better. The second design choice is motivated by the finding that passing the same sequence twice to large linear recurrent models improved performance (Arora et al., 2024). In this setup, models first processed the sequence, and on the second pass they knew what to focus on and preserve in the hidden state. In the diagram, this variant is labelled JRT (Just Read Twice), inspired by the original paper.

To make this applicable to our setup we had to train the model with two passes over the sequence as our model is not trained to length generalize. Combining these two intuitions, we took the initial setup of the LSTM and instead had sequences be processed twice. The hypothesis on this was for LSTMs to also do meta-learning and generalize to OOD domains better. The results contradicted this hypothesis and we saw worse performance. We currently do not have a further explanation on why that may be. For the biLSTM variant, it is possible to improve the model's performance by modifying the training recipe. Our biLSTM results are consistent with (Chen et al., 2018) where they saw an improvement in performance in SNLI from LSTM. However, in Tay et al. (2018) it was seen that biLSTM performed worse on MultiNLI where we saw the opposite. This was also within their architectural framework, so the differences in model settings can also take an affect.

<div class="table-scroll" markdown="1">

| Model | SNLI cross-validation accuracy | MultiNLI text accuracy | MultiNLI parses accuracy |
|---|---:|---:|---:|
| LSTM | (76.53 ± 0.20)% | (49.12 ± 1.18)% | (35.04 ± 1.70)% |
| BiLSTM | **(78.10 ± 0.30)%** | **(51.25 ± 0.99)%** | **(35.14 ± 1.92)%** |
| JRT LSTM | (72.06 ± 0.19)% | (46.84 ± 0.45)% | (33.02 ± 1.76)% |

</div>


## Attention, Qwen and LoRA

### More training is not always better, or is it?

For the next experiment we used a bigger, LLM-style model. Our choice landed on the Qwen family (Qwen Team, 2024), which features decoder-only Transformer-based language models that use causal self-attention. We chose the Qwen2.5 0.5b variant, as it does not require that much compute to fine-tune when using the LoRA technique (Hu et al., 2022). We chose LoRA because it is computationally cheaper than full fine tuning, while still providing a significant change in model behaviour.

![LoRA](resources/lora_attention.png)

Qwen2.5 0.5b comes in two variants: Base and Instruct. The Instruct variant is the Base variant post-trained to act like a chat bot and understand intent better. Our first assumption was that we should go with the Instruct variant, since it was trained longer and understands intent. *It must be better for our task, right...? right?* **Well it was not.** And the truth was slightly more complicated. We evaluated three prompt combinations: Qwen-Base with a prompt tuned for completion (completion), and the Instruct variant with both the completion prompt and a chat-tuned prompt (chat).

<div class="table-scroll" markdown="1">

| Model | Zero-shot accuracy | Macro-F1 |
| ----- | ----: | ----: |
| Qwen Base (completion) | **(53.83 ± 0.09)%** | **(43.94 ± 0.09)%** |
| Qwen Instruct (chat) | (44.50 ± 0.08)% | (36.55 ± 0.11)% |
| Qwen Instruct (completion) | (39.74 ± 0.11)% | (29.19 ± 0.09)% |

</div>

*Zero-shot accuracy and macro-F1 on SNLI for each Qwen model and prompt format.*

As expected Qwen-Instruct performed better when the prompt was tuned for chatting, but the question remained. **Why does the model perform worse after more training than it did at an earlier checkpoint?** One explanation is the task itself. We give the model the premise and hypothesis and an unfinished answer, a format also used in multiple-choice evaluations (X. Wang et al., 2024).

**Premise:** A man is playing a guitar.  
**Hypothesis:** A person is playing an instrument.  
**Answer:**

This pattern is closer to an autoregressive objective than to what one might expect in post-training for the Instruct variant. And this might be the answer to why Base performed better, but digging deeper we find another interesting result. We looked at the distribution of predicted classes for the SNLI dataset.

<div class="table-scroll" markdown="1">

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Qwen Base (completion) | **(70.98 ± 0.16)%** | (0.39 ± 0.02)% | (28.63 ± 0.16)% |
| Qwen Instruct (chat) | **(79.29 ± 0.06)%** | (3.42 ± 0.06)% | (17.29 ± 0.11)% |
| Qwen Instruct (completion) | (14.66 ± 0.05)% | **(85.31 ± 0.05)%** | (0.03 ± 0.00)% |

</div>

*Predicted class distribution on SNLI for each Qwen model and prompt format.*

Depending on the prompt the class that the model favoured the most changed significantly. To us it was very interesting to see that the prompt played such an important role, consistent with earlier findings on prompt sensitivity (Sclar et al., 2024). Even within the same model family the Instruct variant with the same prompt as the base model completely changed its favourite class. This shows just how important prompt tuning is.

It is possible that we got better performance with Qwen-Base because for this specific model we wrote a better prompt, completely by chance. These results pose an interesting question. **How far can we push the prompt optimization?** Could a well prompt-optimized Qwen-Base and Qwen-Instruct outperform our current best performing Qwen-Base-LoRA?

### Is the model unable to speak?

During our experiments we observed that the model heavily favoured one of the output classes. We asked a simple question: *does the model's residual stream of the last token provide more information than what the LM head tells us?* To answer this, we replaced the last layer of the model with an MLP to classify the residual stream of the last token into the three classes we were interested in. The resulting change in architecture can be illustrated as follows:

Original approach:  
`Input → Qwen → LM Head → Vocabulary → A / B / C`

Modified approach:  
`Input → Qwen → MLP → Three class logits`

For Base \+ LoRA \+ MLP, we trained the LoRA adapters first, then froze them to train only the MLP.

We evaluated this method on the MultiNLI dataset.

<div class="table-scroll" markdown="1">

| Model | MultiNLI text accuracy | MultiNLI trees accuracy | Trees macro-F1 |
| ----- | ----: | ----: | ----: |
| Base | (44.12 ± 0.93)% | (36.96 ± 0.53)% | (28.53 ± 0.44)% |
| Base \+ MLP | (74.11 ± 0.66)% | **(40.53 ± 0.98)%** | **(38.98 ± 0.99)%** |
| Base \+ LoRA \+ Generation | **(80.88 ± 0.52)%** | (37.11 ± 1.74)% | (26.24 ± 3.71)% |
| Base \+ LoRA \+ MLP | (80.56 ± 0.79)% | (35.56 ± 1.44)% | (22.32 ± 3.16)% |

</div>

*MultiNLI accuracy on text and parse trees, plus macro-F1 on parse trees.*

On ordinary text, both LoRA-based approaches achieved considerably better results. But when we replaced sentences with their parse trees, **the ranking reversed.** To understand this we looked at the distribution of predicted classes when evaluating on the parse trees.

<div class="table-scroll" markdown="1">

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Base | (24.47 ± 0.92)% | (0.01 ± 0.02)% | **(75.52 ± 0.93)%** |
| Base \+ MLP | **(42.51 ± 12.40)%** | (39.47 ± 10.51)% | (18.02 ± 3.52)% |
| Base \+ LoRA | (3.98 ± 1.83)% | (4.74 ± 2.13)% | **(91.28 ± 3.55)%** |
| Base \+ LoRA \+ MLP | (2.74 ± 1.47)% | (1.47 ± 1.36)% | **(95.79 ± 2.51)%** |

</div>

*Predicted class distribution for each model on MultiNLI parse trees.*

In the case of LoRA fine tuning, replacing the generative head with an MLP actually made the problem worse. On the other hand, adding an MLP to a base model makes it more balanced. This is just one test, so we reasoned we needed a bit more evaluation to state anything. So we ran the same evaluation across 4 different settings.

<div class="table-scroll" markdown="1">

| Model | Entailment | Neutral | Contradiction |
| ----- | ----: | ----: | ----: |
| Base | **(60.69 ± 24.61)%** | (0.36 ± 0.31)% | (38.95 ± 24.88)% |
| Base \+ MLP | **(36.02 ± 5.44)%** | (35.74 ± 2.93)% | (28.23 ± 7.06)% |
| Base \+ LoRA | (27.30 ± 16.00)% | (24.56 ± 13.48)% | **(48.14 ± 28.79)%** |
| Base \+ LoRA \+ MLP | (27.22 ± 16.82)% | (23.71 ± 15.15)% | **(49.07 ± 31.17)%** |

</div>

*Average predicted class distribution across all four evaluation settings, weighted equally.*

These tests gave us more context and pointed us at the conclusion. **We suspect that any form of additional fine-tuning of the model is what solves the imbalance problem.** From the table one can see that the difference in class balance for LoRA before and after adding the MLP layer is negligible, almost zero. On the other hand, adding the MLP layer to the base model already improved the imbalance problem. This suggests that, for the sake of class imbalance, the mechanism of fine-tuning doesn't matter: as long as we do some kind of fine-tuning, the balance will stay in check.

## Conclusion

In this blog post we focused on two of the model families we explored throughout the course. While the BiLSTM was successful, the same cannot be said for the just read twice variant. The latter warrants further research. Moreover we saw a significant increase in the performance when using a transformer-based pretrained language model. We saw that prompt selection is important, and the model that was trained for longer might not always get the best performance. It also turned out that the MLP head is not as impactful as we thought, because LoRA can achieve the same class balance. **Key takeaway?** Search for better prompts before starting fine tuning.

## AI Disclosure

Throughout the course, we used AI for assistance in code writing and bug fixes. In this blog post, AI was used for grammar fixes and help with the TikZ plot code. The AI tools were not used for any intellectual contribution.

## References

Arora, S., Timalsina, A., Singhal, A., Spector, B., Eyuboglu, S., Zhao, X., Rao, A., Rudra, A., & Ré, C. (2024). *Just read twice: Closing the recall gap for recurrent language models* [Preprint]. arXiv:2407.05483

Bowman, S. R., Angeli, G., Potts, C., & Manning, C. D. (2015). A large annotated corpus for learning natural language inference. In L. Màrquez, C. Callison-Burch, & J. Su (Eds.), *Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing* (pp. 632–642). Association for Computational Linguistics. doi:10.18653/v1/D15-1075

Chen, Q., Ling, Z.-H., & Zhu, X. (2018). Enhancing sentence embedding with generalized pooling. In E. M. Bender, L. Derczynski, & P. Isabelle (Eds.), *Proceedings of the 27th International Conference on Computational Linguistics* (pp. 1815–1826). Association for Computational Linguistics. ACL Anthology ID C18-1154

Graves, A., & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks, 18*(5–6), 602–610. doi:10.1016/j.neunet.2005.06.042

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. doi:10.1162/neco.1997.9.8.1735

Hochreiter, S., Younger, A. S., & Conwell, P. R. (2001). Learning to learn using gradient descent. In G. Dorffner, H. Bischof, & K. Hornik (Eds.), *Artificial neural networks — ICANN 2001* (Lecture Notes in Computer Science, Vol. 2130, pp. 87–94). Springer. doi:10.1007/3-540-44668-0_13

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *Proceedings of the Tenth International Conference on Learning Representations*.

Qwen Team. (2024). *Qwen2.5 technical report* [Preprint]. arXiv:2412.15115v1

Sclar, M., Choi, Y., Tsvetkov, Y., & Suhr, A. (2024). Quantifying language models’ sensitivity to spurious features in prompt design or: How I learned to start worrying about prompt formatting. In *Proceedings of the Twelfth International Conference on Learning Representations*.

Tay, Y., Luu, A. T., & Hui, S. C. (2018). Compare, compress and propagate: Enhancing neural architectures with alignment factorization for natural language inference. In E. Riloff, D. Chiang, J. Hockenmaier, & J. Tsujii (Eds.), *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing* (pp. 1565–1575). Association for Computational Linguistics. doi:10.18653/v1/D18-1185

Wang, J. X., Kurth-Nelson, Z., Kumaran, D., Tirumala, D., Soyer, H., Leibo, J. Z., Hassabis, D., & Botvinick, M. (2018). Prefrontal cortex as a meta-reinforcement learning system. *Nature Neuroscience, 21*(6), 860–868. doi:10.1038/s41593-018-0147-8

Wang, X., Ma, B., Hu, C., Weber-Genzel, L., Röttger, P., Kreuter, F., Hovy, D., & Plank, B. (2024). “My answer is C”: First-token probabilities do not match text answers in instruction-tuned language models. In L.-W. Ku, A. Martins, & V. Srikumar (Eds.), *Findings of the Association for Computational Linguistics: ACL 2024* (pp. 7407–7416). Association for Computational Linguistics. doi:10.18653/v1/2024.findings-acl.441

Williams, A., Nangia, N., & Bowman, S. R. (2018). A broad-coverage challenge corpus for sentence understanding through inference. In M. Walker, H. Ji, & A. Stent (Eds.), *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers)* (pp. 1112–1122). Association for Computational Linguistics. doi:10.18653/v1/N18-1101
