# Building a classification request

Follow the [API setup](../../README.md) and run [Main.ipynb](Main.ipynb) from top to bottom.

1. Load the OpenRouter key and construct the OpenAI client.
2. Trace a single review through `build_prompt` and `generate_response`. Inspect the raw reply for extra explanation.
3. Inspect `build_messages`. The system message describes the task, demonstration pairs show the expected answer format and the final user message contains the unseen review.
4. Call `classify_review` with different example sets. Keep the review fixed and record both the label and any extra text.

The next project repeats this comparison across a dataset. The introductory router can select different models, so use the evaluator with a fixed model for comparisons.

[Back to Prompt design](../)
