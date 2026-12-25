# Prompt design

The task is to classify an Arabic hotel review as Positive or Negative. Start with the Learn notebook to inspect the actual messages. Then run the evaluation notebook to compare strategies across the same labeled examples.

| Strategy | What appears before the test review |
| --- | --- |
| Zero-shot | Instructions only |
| One-shot | Instructions and one labeled demonstration |
| Few-shot | Instructions and several demonstrations |

Keep the test review out of the demonstrations. For a mixed review such as “الغرفة جميلة لكن التجربة كانت محبطة”, check whether the prediction reflects the overall verdict. Compare token usage and latency when accuracy ties.

[Back to 04 - LLM API Fundamentals](../)

## Explore

- [Learn](Learn/)
- [LLM Prompt Evaluation Engine](LLM%20Prompt%20Evaluation%20Engine/)
