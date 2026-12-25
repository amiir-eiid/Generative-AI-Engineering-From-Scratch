# Comparing zero-shot, one-shot and few-shot classification

Complete the [API setup](../../README.md). Run [evaluator.ipynb](evaluator.ipynb) in order from this directory.

`build_messages` constructs the conversation. `predict` runs one request and records output, timing and token usage. `evaluate` repeats it across labeled reviews. `summarize` aggregates the predictions, including F1.

## Reading the saved run

[results.csv](results.csv) contains six reviews per strategy. Zero-shot, one-shot and few-shot each scored 6/6. These are repeated measurements on six distinct reviews. The tie gives little evidence about which approach generalizes better.

- Compare raw_output with prediction and valid to diagnose formatting problems.
- Compare prediction with expected to find classification mistakes.
- Group by strategy and compare input_tokens and latency for the same reviews. Check model before comparing runs.

To extend the benchmark, add unseen reviews to EVAL_DATA, label them before running and keep EXAMPLES fixed.

[Back to Prompt design](../)
