# Checking causal attention

The NumPy implementation provides a numerical reference for the trainable PyTorch version. Both project inputs into queries, keys and values, apply rotary position information and mask disallowed scores before softmax. Multiplying the resulting weights by the values gives one context vector per query.

```bash
python -m pip install numpy torch pytest pandas matplotlib
python -m pytest Tests
python -m experiments.benchmark
python -m experiments.associative_retrieval
```

Start with equivalence and gradient tests. Then compare timings in [the saved benchmark](attention_benchmark.csv). Device and sequence length affect timings. The retrieval experiment asks whether the model can use an earlier association to recover a requested value.

[Back to Self-attention and causal mask](../)

## Explore

- [attention_engine](attention_engine/)
- [experiments](experiments/)
- [Images](Images/)
- [Tests](Tests/)
