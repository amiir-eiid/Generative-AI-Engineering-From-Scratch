<div align="center">

# Self-Attention & Causal Masking

**Trace attention weights in NumPy, then compare two PyTorch backends with the same projections.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-285682?style=flat-square&logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Validation](#validation) · [Benchmarks](#benchmarks) · [Experiments](#experiments)

</div>

---

| **2** | **8** | **5** | **1,024** |
| :---: | :---: | :---: | :---: |
| Implementations | Equivalence cases | Benchmark lengths | Longest measured sequence |

## Overview

Change the last half of a sequence. If an earlier output changes too, the attention layer has seen the future. I use that test twice, once on the output values and once on the gradients flowing back to the inputs.

The [NumPy engine](Attention%20Engine%20From%20Scratch/attention_engine/numpy_engine.py) exposes every intermediate operation. The [PyTorch engine](Attention%20Engine%20From%20Scratch/attention_engine/torch_engine.py) packs all three projections into one linear layer and offers a manual path and PyTorch's scaled dot-product attention (SDPA).

## Architecture

![A causal five-token mask with key 1 padded. Query 3 can use keys 0, 2 and 3. The diagram follows projections, masked scores and the weighted sum.](assets/causal-mask.png)

For an input with batch size `B`, sequence length `T`, width `D` and `H` heads, let `d = D / H`. Each head computes scores by dividing the query–key dot products by the square root of `d`.

| Operation | Shape | Implementation detail |
| --- | --- | --- |
| Project and split | Three tensors `[B, H, T, d]` | NumPy uses separate matrices. PyTorch splits the packed projection. |
| Apply RoPE | Same shape | Rotate adjacent pairs in queries and keys. Head width must be even when enabled. |
| Apply mask | `[B, 1, T, T]` | Broadcast the same allowed positions over heads. |
| Normalize and mix | Weights `[B, H, T, T]` | A row with no valid keys contributes zero, avoiding undefined probabilities. |
| Combine and project | `[B, T, D]` | Concatenate head outputs and apply the output matrix. |

**Mask convention.** In `valid_tokens`, a true entry marks a usable **key**. Padded queries can still attend to earlier valid keys. Exclude padded positions from the loss and clear their outputs when your application requires it. Custom positions must be strictly increasing and have length `T`.

## Quick start

Start from the folder containing this README. The NumPy example only needs NumPy. The remaining packages support the PyTorch comparisons, tests, plots and notebooks.

```bash
cd "Attention Engine From Scratch"
python -m pip install numpy torch pytest pandas matplotlib jupyterlab
```

Run this example from the engine directory. A sequence with four positions should have no attention weight above the diagonal.

```python
import numpy as np
from attention_engine.numpy_engine import NumPyAttentionEngine

x = np.random.default_rng(7).normal(size=(1, 4, 32))
layer = NumPyAttentionEngine(d_model=32, num_heads=4, use_rope=True)
y, weights = layer.forward(x, causal=True)
assert y.shape == x.shape
assert weights.shape == (1, 4, 4, 4)
assert np.count_nonzero(np.triu(weights, k=1)) == 0
np.testing.assert_allclose(weights.sum(-1), 1.0)
```

To compare PyTorch execution paths, reuse the same layer and disable dropout. Only the manual path exposes the attention matrix.

```python
import torch
from attention_engine.torch_engine import AttentionEngine

layer = AttentionEngine(d_model=32, num_heads=4, dropout=0.0).eval()
x = torch.randn(2, 6, 32)
with torch.no_grad():
    manual, weights = layer(x, backend="manual", return_weights=True)
    sdpa = layer(x, backend="sdpa")
torch.testing.assert_close(manual, sdpa, rtol=1e-4, atol=1e-5)
```

## Validation

From the same engine directory, run `python -m pytest -q Tests`. Running modules from this directory keeps the local `attention_engine` package on the import path.

| Test file | What it checks |
| --- | --- |
| [NumPy invariants](Attention%20Engine%20From%20Scratch/Tests/test_numpy_engine.py) | RoPE at position zero, norm preservation, relative offsets, empty rows, large scores and causal prefixes. |
| [Backend equivalence](Attention%20Engine%20From%20Scratch/Tests/test_equivalence.py) | Copy transposed NumPy weights into PyTorch and compare all eight combinations of causality, RoPE and padding. |
| [Gradients](Attention%20Engine%20From%20Scratch/Tests/test_gradients.py) | Check the manual path against numerical derivatives and verify that a loss on the prefix gives zero gradient to later inputs. |

## Benchmarks

![Paired latency bars for manual attention and SDPA from 64 to 1,024 tokens. The largest median gap occurs at 1,024.](assets/attention-latency.png)

The [recorded CSV](Attention%20Engine%20From%20Scratch/attention_benchmark.csv) uses five sequence lengths. The [benchmark script](Attention%20Engine%20From%20Scratch/experiments/benchmark.py) sets batch size 1, width 256, eight heads, causal attention, RoPE and zero dropout. Each setting has five warm-up calls and 20 measurements.

| At 1,024 tokens | Manual | SDPA |
| --- | ---: | ---: |
| Median forward time | 2.696 ms | 0.879 ms |
| Reported p95 | 3.886 ms | 2.957 ms |
| Peak extra allocation | 167.01 MiB | 39.01 MiB |

The manual path took **3.07×** as long at the median for this length. At 512 tokens, SDPA had a lower median but a higher reported p95. With 20 samples, the script's p95 index selects the largest measurement. Hardware details are absent from the CSV. Compare runs on your own device before choosing a backend.

Run `python -m experiments.benchmark` from the engine directory to reproduce the sweep. **This writes a new `attention_benchmark.csv` in the current directory.** Save the reference file first if you want to compare runs. The memory fields require CUDA.

## Experiments

[Associative recall](Attention%20Engine%20From%20Scratch/experiments/associative_retrieval.py) trains a small model to retrieve the value associated with a queried ID. Run `python -m experiments.associative_retrieval` for the 1,500-step training run. The script evaluates memory sizes 2, 4, 8, 12 and 16. Compare classification accuracy with the fraction of times each head's largest weight lands on the correct memory slot.

[Head 1](Attention%20Engine%20From%20Scratch/Images/Attention_Head%201.png) · [Head 2](Attention%20Engine%20From%20Scratch/Images/Attention_Head%202.png) · [Head 3](Attention%20Engine%20From%20Scratch/Images/Attention_Head%203.png) · [Head 4](Attention%20Engine%20From%20Scratch/Images/Attention_Head%204.png)

In these saved maps, the red square identifies the target key on the final query row. A head can attend to that position even if the classifier predicts the wrong value.

**Notebook path** · [Basic attention](attention_fundamentals.ipynb) → [Learnable weights](learnable_attention.ipynb) → [QKV projections](QKV%20Projection.ipynb) → [Multi-head masking](Causal_MultiHeadAttention.ipynb). The final two SDPA snippets in the last notebook refer to variables outside their scope. Use the engine example above for a self-contained comparison.

---

**Transformer series** · [Byte-level BPE](../ByteBPE-Building-a-Tokenizer-from-Scratch/) · [Embeddings and position](../Embeddings%20%26%20positional_encoding/) · **Causal attention** · [Decoder blocks](../Decoder%20blocks%20and%20normalization/) · [Text generation](../Logits%2C%20Stoftmax%20%26%20Decoding/) · [Tiny GPT](../Tiny-GPT%20Language%20Model/)

Built by [Amir Mansour](https://github.com/amiir-eiid) as part of [Generative AI from Scratch](../../).
