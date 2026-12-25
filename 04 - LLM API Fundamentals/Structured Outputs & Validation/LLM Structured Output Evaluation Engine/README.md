# Evaluating structured Arabic review analysis

Follow the [API setup](../../README.md), then run `python evaluator.py` here. [The script](evaluator.py) evaluates four reviews in two modes and writes [results.json](results.json). Running the module also executes the benchmark.

Both modes include the schema in the system prompt. Structured mode additionally submits a strict JSON schema through response_format. This isolates the effect of requesting provider enforcement while keeping the instructions consistent.

## Expected response

For “الفندق نظيف والخدمة ممتازة.” a valid example is

```json
{
  "sentiment": "Positive",
  "summary": "أشاد النزيل بنظافة الفندق والخدمة الممتازة.",
  "positive_aspects": ["نظافة الفندق", "الخدمة الممتازة"],
  "complaints": []
}
```

ReviewAnalysis requires all four fields, forbids extra keys and restricts sentiment to Positive or Negative. Empty lists represent missing evidence.

## Diagnose a run

| Status | First thing to inspect |
| --- | --- |
| api_error | Provider support, model ID, credentials and error message |
| incomplete | Missing choices, empty content or finish reason |
| invalid_json | JSON syntax or Markdown surrounding the object |
| invalid_schema | Missing fields, unexpected keys, types and label spelling |
| success | Compare prediction with expected even after validation passes |

JSON and schema validity use completed responses as the denominator. Accuracy uses all requests, so failed requests count against it. Average latency includes failed attempts. Average tokens uses only rows with usage data.

The saved run has four successful, correct predictions in each mode. Only sentiment is scored against a reference. Review the Arabic summary and extracted details manually for unsupported claims.

[Back to Structured Outputs & Validation](../)
