# From generated text to validated review data

Complete the [API setup](../README.md). Open the notebooks in this order.

1. [Structured outputs fundamentals](Structured%20Outputs%20Fundamentals.ipynb) requests JSON and parses the returned text.
2. [JSON Schema and data types](JSON%20Schema%20%26%20Data%20Types.ipynb) defines fields and checks candidate objects using a Draft 2020-12 validator.
3. [Structured generation](Structured%20Generation%20Technique.ipynb) sends a response format to the API and checks the result locally.
4. [Pydantic validation](Pydantic%20%26%20Output%20Validation.ipynb) derives a schema from a Python model and validates the response.

## Try three failure cases

A trailing comma breaks JSON parsing. A string where a list is required can parse successfully and fail validation. A well-formed object with the wrong sentiment passes both checks and fails the label comparison. The evaluator below records these outcomes separately.

[Back to 04 - LLM API Fundamentals](../)

## Explore

- [LLM Structured Output Evaluation Engine](LLM%20Structured%20Output%20Evaluation%20Engine/)
