# Training and evaluating a language model

Start in **Train a tiny GPT** for the complete workflow. Follow the scripts from corpus preparation through training, evaluation and generation. The **Validation and perplexity** folder isolates two decisions from that workflow.

- How well does the model predict unseen tokens? Compute mean negative log likelihood over valid targets.
- When should training stop? Track the best validation loss and count consecutive checks without sufficient improvement.

The [saved evaluation](Train%20a%20tiny%20GPT/results/evaluation.txt) reports loss 4.137102 and perplexity 62.621096 across 41,984 target tokens. Compare perplexities only with the same tokenization and evaluation data.

[Repository overview](../)

## Explore

- [Train a tiny GPT](Train%20a%20tiny%20GPT/)
- [Validation and perplexity](Validation%20and%20perplexity/)
