# Autoregressive text generation

[The implementation](generation.py) separates choosing a token from extending a batch. Install PyTorch and run `python -m unittest test_generation` here.

- `select_next_token` uses greedy selection when sampling is disabled or temperature is zero. For sampling, top-k limits the candidate count and top-p retains a prefix of the ranked distribution that reaches the requested probability mass.
- `generate` repeatedly supplies a bounded context to the model. It tracks completion per sequence so one row can finish while another continues. Set a seed for repeatable sampling in the same environment.

```python
import torch
from generation import select_next_token

scores = torch.tensor([[1.0, 4.0, 2.0]])
assert select_next_token(scores, do_sample=False).item() == 1
```

The result is the index of the largest score. Try sampling with top_k=1 to check that only that token remains eligible.

[Back to Logits, Stoftmax & Decoding](../)
