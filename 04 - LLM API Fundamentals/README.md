# Evaluating LLM APIs with Arabic hotel reviews

The first experiment changes the examples supplied to a classifier. The second changes how the API is asked to produce JSON. Both use labeled Arabic reviews so you can check predictions independently of response formatting.

## Setup

```bash
python -m pip install jupyter openai python-dotenv scikit-learn jsonschema requests "pydantic>=2"
```

Create a private `.env` in the working directory of each API experiment or export these variables in your shell.

```dotenv
OPENROUTER_API_KEY=your_private_key
EVAL_MODEL=provider/model:free
```

Replace the placeholder with a specific free OpenRouter model. For structured mode, the provider must support the requested JSON schema parameters. The introductory notebook uses the free router directly. Keep credentials out of notebook cells and saved outputs.

## Reproduce the experiments

1. Run the Learn notebook under Prompt design, then the prompt evaluator. Inspect the CSV for unexpected labels.
2. Work through the four Structured Outputs notebooks, then run the Python evaluator. Inspect the JSON for parsing, validation and classification failures.

Live calls require network access. Reruns can overwrite saved results. Keep a copy if you want to compare models.

[Repository overview](../)

## Explore

- [Prompt design](Prompt%20design/)
- [Structured Outputs & Validation](Structured%20Outputs%20%26%20Validation/)
