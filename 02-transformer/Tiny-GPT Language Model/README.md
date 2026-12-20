<div align="center">

# Tiny GPT — From Scratch

**A compact, GPT-style language model implementation that makes the internals visible.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Parameters](https://img.shields.io/badge/Parameters-5.31M-526ca9?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research_prototype-199e8a?style=flat-square)

[Architecture](#architecture) · [Quick Start](#quick-start) · [Inference Optimization](#inference-optimization) · [Validation](#validation) · [Project Structure](#project-structure)

</div>

---

## Overview

What actually happens between a sequence of token IDs and the next token a GPT model generates?

I built **Tiny GPT** to explore that question from an engineering perspective — implementing a decoder-only Transformer in PyTorch, tracing the data through its internal components, validating its behavior, and measuring the cost of inference.

Rather than wrapping a pretrained model or relying on a high-level Transformer implementation, this project builds the core architecture and generation pipeline directly using PyTorch primitives. It also investigates a practical optimization: avoiding unnecessary vocabulary projections when generation only needs the most recent token's logits.

| **5.31M** | **4** | **35.2%** | **256×** |
| :---: | :---: | :---: | :---: |
| Trainable parameters | Decoder blocks | Lower median forward latency* | Smaller returned logits tensor* |

<sub>*Measured in the included CPU reference benchmark with a batch of two 256-token sequences. Not a general performance guarantee.</sub>

> **Project scope:** This is a randomly initialized, educational implementation inspired by GPT-style architectures, not an official GPT-2 release, a pretrained checkpoint, or a trained language model. The current experiments operate on synthetic token IDs and measure implementation correctness and inference behavior, not language quality.

## Architecture

<p align="center">
  <img src="assets/architecture.png" alt="Tiny GPT model architecture: token IDs, token and learned positional embeddings, four decoder blocks, and two output paths through final layer normalization and a vocabulary projection" width="100%">
</p>

The model maps token IDs to dense representations, adds learned positional embeddings, and passes the resulting hidden states through four independent Transformer decoder blocks. A final layer normalization and a language-model head produce raw vocabulary logits.

### Model specification

| Component | Default configuration |
| --- | --- |
| Architecture | Decoder-only Transformer |
| Vocabulary size | 8,192 |
| Maximum context | 256 tokens |
| Embedding / hidden dimension | 256 |
| Decoder layers | 4 |
| Attention heads | 4 per layer |
| Head dimension | 64 |
| Feed-forward dimension | 1,024 |
| Activation | GELU |
| Positional encoding | Learned absolute embeddings |
| Normalization | Pre-LayerNorm + final LayerNorm |
| Dropout | 0.1 |
| Linear biases | Disabled by default |
| Weight tying | Enabled |
| Trainable parameters | 5,313,024 |

All model dimensions are configurable through [`GPTConfig`](tiny_gpt/config.py).

### Inside the decoder block

<p align="center">
  <img src="assets/decoder-block.png" alt="Pre-normalized decoder block with causal multi-head attention, GELU feed-forward network, and two residual connections" width="100%">
</p>

Each block combines two independent residual sublayers:

- **Causal multi-head self-attention:** a packed QKV projection, scaled dot-product attention, a lower-triangular causal mask, attention dropout and an output projection. Future positions are masked to preserve autoregressive behavior.
- **Feed-forward network:** expands hidden states from 256 to 1,024 features, applies GELU, projects back to 256, then applies dropout.
- **Pre-normalization and residual connections:** normalize the input before each sublayer and add the transformed result back to the residual stream.

A depth-aware initialization strategy scales the residual output projections. Weight tying shares the token embedding matrix with the language-model head, eliminating **2,097,152** duplicate parameters without eliminating the output matrix multiplication.

## Core features

| Feature | Implementation |
| --- | --- |
| Custom Transformer internals | Manual causal attention, embeddings, feed-forward layers and decoder blocks |
| Configurable architecture | Frozen, validated dataclass for dimensions and hyperparameters |
| Autoregressive decoding | Token-by-token generation over a sliding context window |
| Sampling strategies | Greedy decoding, temperature, top-k and top-p (nucleus) sampling |
| Batch-aware stopping | EOS termination, PAD for completed sequences, and true sequence lengths |
| Reproducibility | Optional seeded sampling and controlled benchmark inputs |
| Efficient output path | Last-token-only normalization and vocabulary projection |
| Engineering validation | Automated tests for causality, numerical agreement, gradients and serialization |

## Quick Start

### 1. Set up the project

Use Python 3.10 or newer and PyTorch 2.1 or newer. If you already have a compatible CUDA-enabled PyTorch installation, keep it.

From the directory containing `pyproject.toml`:

```bash
python -m pip install -e .
```

The editable install makes `tiny_gpt` importable from the selected Python environment.

### 2. Create a model

```python
import torch
from tiny_gpt import GPT, GPTConfig

torch.manual_seed(42)

config = GPTConfig()
model = GPT(config).eval()

input_ids = torch.tensor([[15, 31, 96]], dtype=torch.long)

with torch.inference_mode():
    full_logits = model(input_ids)
    next_logits = model(input_ids, last_token_only=True)

print(full_logits.shape)  # torch.Size([1, 3, 8192])
print(next_logits.shape)  # torch.Size([1, 1, 8192])
print(sum(p.numel() for p in model.parameters()))  # 5313024
```

The model returns raw logits; softmax is applied by the sampling pipeline when probabilities are needed.

### 3. Generate tokens

```python
from tiny_gpt import generate

ids, lengths = generate(
    model,
    input_ids,
    context_size=config.context_size,
    max_new_tokens=5,
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    last_token_only=True,
    seed=42,
)

print(ids[0, input_ids.size(1):lengths[0].item()].tolist())
```

This generates synthetic token IDs, not natural-language responses. Inputs must be nonempty, equal-length, unpadded `torch.long` tensors with IDs in the vocabulary range. Greedy generation is available through `do_sample=False` or `temperature=0`.

## Inference Optimization

A standard forward pass produces logits for every position, but an autoregressive generation step only consumes the last position.

Tiny GPT exposes two execution paths:

```python
# Full sequence: useful for next-token training objectives.
logits = model(input_ids)                         # [B, T, V]

# Generation: slice hidden states before final normalization and LM head.
next_logits = model(input_ids, last_token_only=True)  # [B, 1, V]
```

Instead of projecting all hidden states onto the vocabulary and discarding most of the result, the optimized path slices the final hidden state **before** the final normalization and language-model head. Because these operations are position-wise, the selected logits agree within floating-point tolerance.

<p align="center">
  <img src="assets/benchmark.png" alt="CPU benchmark comparing median forward time 104.016 milliseconds versus 67.446 milliseconds and returned logits storage 16 MiB versus 64 KiB" width="100%">
</p>

### Reference benchmark results

| Metric | Full logits | Last-token-only | Improvement |
| --- | ---: | ---: | ---: |
| Median forward latency | 104.016 ms | 67.446 ms | 35.2% lower |
| Returned logits storage | 16 MiB | 64 KiB | 256× smaller |
| Returned tensor shape | `[2, 256, 8192]` | `[2, 1, 8192]` | One position instead of 256 |

**Maximum absolute difference at the last position:** `4.76837158203125e-07`.

Benchmark conditions: PyTorch 2.16.0+cpu, FP32, one CPU thread, batch size 2, context length 256, three warm-up pairs and 20 measured forward calls per mode; execution order alternates between modes. See the original [benchmark log](results/benchmark.txt) and [implementation](experiments/benchmark.py).

These measurements apply to this reference run; latency varies across hardware and software environments. The storage comparison concerns the **returned logits tensor**, not total model memory. Both modes still process all input positions through the decoder; this is not KV caching.

Reproduce the experiment:

```bash
python -m experiments.benchmark
python -m experiments.benchmark --length 64 --runs 5
```

If CUDA is available in your PyTorch installation:

```bash
python -m experiments.benchmark --device cuda
```

## Validation

Correct tensor shapes are necessary, but they do not prove that a Transformer behaves correctly. The test suite verifies model invariants and generation logic.

| What is tested | Why it matters |
| --- | --- |
| Causal prefix invariance | Changing future input must not change earlier logits |
| Manual attention vs. PyTorch SDPA | Checks the custom attention implementation against a reference |
| Full vs. optimized logits | Validates the last-token-only output path |
| Gradient flow and initialization | Checks finite, nonzero gradients and residual initialization |
| Parameter counts and weight tying | Verifies the architecture and shared parameter identity |
| Checkpoint serialization | Ensures save/reload preserves outputs and weight tying |
| Sampling and EOS handling | Checks filtering, seeds, stopping, padding and input validation |

The included [reference test log](results/tests.txt) reports **17 tests: 16 passed, 1 skipped** (CUDA unavailable). GPU correctness is not established by that CPU run.

Run the suite:

```bash
python -m unittest discover -v
python -m experiments.inspect_model
```

See also the [sample generation trace](results/sample.txt) and the [test sources](tests/).

## Project Structure

```text
tiny-gpt/
├── tiny_gpt/
│   ├── config.py          # validated model configuration
│   ├── embeddings.py      # token + position embeddings
│   ├── attention.py       # manual causal multi-head attention
│   ├── feedforward.py     # GELU-based MLP
│   ├── block.py           # pre-norm decoder block
│   ├── model.py           # complete GPT and output head
│   └── generation.py      # sampling and autoregressive decoding
├── experiments/
│   ├── benchmark.py       # latency and logits storage
│   └── inspect_model.py   # logits and generation inspection
├── tests/
│   ├── test_gpt.py        # architecture and numerical checks
│   └── test_generation.py # decoding behavior
├── results/
│   ├── benchmark.txt
│   ├── sample.txt
│   └── tests.txt
├── assets/                # original architecture and benchmark diagrams
├── pyproject.toml
└── README.md
```

Suggested reading order: [model](tiny_gpt/model.py) → [decoder block](tiny_gpt/block.py) → [attention](tiny_gpt/attention.py) → [generation](tiny_gpt/generation.py) → [benchmark](experiments/benchmark.py).

## Current Limitations & Future Work

The current implementation focuses on the foundations of GPT architecture and the inference loop. It does not include pretrained weights, a text tokenizer, a dataset, a full training pipeline, or a KV cache. Generation supports unpadded prompts of equal length. When the context window slides, learned positional IDs restart.

Natural extensions include:

- [ ] Integrate a tokenizer and text dataset.
- [ ] Train with an autoregressive next-token objective and evaluate on held-out data.
- [ ] Implement KV caching and measure end-to-end generation throughput.
- [ ] Extend validation and benchmarking to compatible CUDA hardware.

## Author

**Amir Mansour**

Built as part of my Generative AI engineering journey, moving from understanding Transformer internals to implementing, testing, and optimizing them.

[GitHub profile](https://github.com/amir-4)

---

<div align="center">

**Build the model. Understand the internals. Measure what matters.**

</div>
