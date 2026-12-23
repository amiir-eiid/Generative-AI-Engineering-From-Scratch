<div align="center">

# Tiny GPT — From Scratch to Training

**An end-to-end language model training system built with PyTorch.**

From a raw text corpus to a trained decoder-only Transformer — custom tokenizer,  
next-token training, mixed precision, validation, checkpointing and text generation.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Parameters](https://img.shields.io/badge/Parameters-5.09M-5256A3?style=flat-square)
![Mixed precision](https://img.shields.io/badge/Training-BF16-0078D4?style=flat-square)
![Tests](https://img.shields.io/badge/Reference%20tests-46%20passed-2EA44F?style=flat-square)

[Results](#training-results) · [Architecture](#model-architecture) · [Engineering](#training-engineering) · [Reproduce](#quick-start) · [Tests](#engineering-validation)

</div>

---

## Overview

Building a Transformer is only half the problem. Training it reliably requires a complete system around the model: a tokenizer, correctly shifted targets, an optimizer, a learning-rate schedule, efficient numerical computation, evaluation and recoverable experiment state.

I built this project to bring those pieces together. It extends my original Tiny GPT architecture into a working, single-device language-model training pipeline, using PyTorch primitives rather than a pretrained model or a high-level training framework.

The model starts with randomly initialized weights and learns an autoregressive next-token prediction objective on a subset of TinyStories. The recorded experiment completes five epochs on CUDA using BF16 mixed precision, with validation after every epoch.

### Reference run at a glance

| **5.09M** | **62.62** | **68.8K** | **46/46** |
| :---: | :---: | :---: | :---: |
| Trainable parameters¹ | Final validation perplexity | Training tokens/sec² | Reference tests passed |

| **189.59 MiB** | **910** | **27.05 s** | **1.86M** |
| :---: | :---: | :---: | :---: |
| Peak allocated CUDA memory² | Optimizer updates | Training-only time² | Target-token presentations |

<sub>¹ Calculated from the architecture with the actual 7,340-token vocabulary and tied weights. ² Measurements from the recorded BF16 run; hardware-dependent. Throughput is total training targets divided by total measured training time; timing excludes validation, checkpoint I/O, data preparation and setup. Allocated memory is PyTorch's peak allocation, not total GPU usage.</sub>

## End-to-end pipeline

```mermaid
flowchart TD
    A["TinyStories · raw text"] --> B["Contiguous train / validation split"]
    B --> C["Train split only"]
    B --> D["Held-out validation text"]
    C --> E["Train byte-level BPE tokenizer"]
    E --> F["Encode training tokens"]
    E --> G["Encode validation tokens"]
    D --> G
    F --> H["uint16 memory-mapped dataset"]
    G --> I["Held-out dataset"]
    H --> J["Shifted input and target windows"]
    J --> K["Tiny GPT · causal next-token prediction"]
    K --> L["FP32 cross-entropy · backward pass"]
    L --> M["Gradient accumulation · AdamW · LR schedule"]
    M --> K
    M --> N["Epoch-end FP32 validation"]
    I --> N
    N --> O["Model selection · early stopping"]
    O --> P["Latest checkpoint + metrics"]
    O --> Q["Best checkpoint"]
    Q --> R["Evaluate / generate text"]
```

## Training results

The following measurements are taken from the committed [epoch metrics](results/metrics.csv) and independently reported [evaluation output](results/evaluation.txt), not estimated benchmarks.

| Epoch | Train loss | Validation loss | Validation perplexity | Training time (s) | Tokens/sec |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.0898 | 4.7981 | 121.28 | 6.70 | 55,527 |
| 2 | 4.3095 | 4.4109 | 82.34 | 5.02 | 74,086 |
| 3 | 4.0328 | 4.2662 | 71.25 | 5.10 | 72,933 |
| 4 | 3.8825 | 4.1721 | 64.85 | 5.02 | 74,201 |
| **5** | **3.7957** | **4.1371** | **62.62** | **5.20** | **71,570** |

### Validation perplexity by epoch

```mermaid
xychart-beta
    title "Validation perplexity (lower is better)"
    x-axis "Epoch" [1, 2, 3, 4, 5]
    y-axis "Perplexity" 0 --> 130
    line [121.28, 82.34, 71.25, 64.85, 62.62]
```

- Validation perplexity decreased by **48.4%** from epoch 1 to epoch 5.
- Validation loss decreased by **13.8%**, from 4.7981 to 4.1371.
- Each epoch processed 372,224 training targets and 41,984 validation targets.
- The model performed 182 optimizer updates per epoch, for 910 total.
- CUDA peak memory remained at 189.59 MiB allocated and 220 MiB reserved throughout this run.

**Model selection:** validation loss improved in every epoch, so epoch 5 was selected as the best checkpoint. Early stopping was implemented and tested, but did not trigger during this five-epoch experiment.

Final evaluation of the selected checkpoint:

```text
Validation loss: 4.137102
Perplexity: 62.621096
Evaluated target tokens: 41,984
```

These results establish learning on the held-out portion of this corpus. They are not evidence of general-purpose language understanding, and perplexity is not directly comparable across different tokenizers or datasets. No matched FP32 training run is claimed here.

## Dataset & tokenizer

The download script streams up to 2,000 examples from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and writes a local UTF-8 corpus.

| Property | Recorded dataset |
| --- | ---: |
| Raw corpus | Approximately 1.65 MiB |
| Training characters | 1,534,428 |
| Validation characters | 170,492 |
| Requested validation fraction | 10% |
| Requested vocabulary | 8,192 |
| Actual BPE vocabulary | 7,340 |
| Training token IDs | 372,395 |
| Validation token IDs | 42,093 |
| Combined token IDs | 414,488 |
| Context length | 256 tokens |
| Binary storage | Little-endian uint16 |

The split happens **before** training the byte-level BPE tokenizer, so validation text is not used to fit its vocabulary. The tokenizer includes PAD, UNK and EOS tokens (IDs 0, 1 and 2). BPE uses a minimum merge frequency of two; the requested vocabulary is an upper target rather than a guarantee.

Training then reads tokens through NumPy memory mapping. For each window, inputs contain T tokens and targets are those same tokens shifted by one position. With the default stride of 256, only complete input/target windows are used, which explains the difference between stored token counts and evaluated targets.

See the [data preparation implementation](scripts/prepare_data.py), [dataset loader](tiny_gpt/lm_data.py) and [recorded metadata](data/day16_sample/metadata.json).

## Model architecture

<p align="center">
  <img src="assets/architecture.png" alt="Decoder-only Tiny GPT architecture with input embeddings, four Transformer decoder blocks, normalization and a language-model head" width="100%">
</p>

<sub>Architecture illustration from the original Tiny GPT implementation; the vocabulary is replaced by the fitted tokenizer's actual size for this training run.</sub>

| Component | Training configuration |
| --- | --- |
| Architecture | Decoder-only Transformer |
| Trainable parameters | 5,094,912 (calculated) |
| Vocabulary | 7,340 |
| Maximum context | 256 tokens |
| Hidden dimension | 256 |
| Transformer decoder layers | 4 |
| Attention heads | 4 |
| Attention head dimension | 64 |
| Feed-forward dimension | 1,024 |
| Activation | GELU |
| Positional encoding | Learned absolute embeddings |
| Normalization | Pre-LayerNorm + final LayerNorm |
| Dropout | 0.1 |
| Linear layer biases | Disabled by default |
| Input/output weight tying | Enabled |

<p align="center">
  <img src="assets/decoder-block.png" alt="Pre-normalized decoder block with causal multi-head self-attention, residual connections and a GELU feed-forward network" width="88%">
</p>

The architecture implements packed QKV projections, causal attention, residual connections, learned positional embeddings and depth-aware initialization. Weight tying shares the token embedding matrix with the output language-model head. The training path exposes logits for every sequence position, while generation can project only the last hidden state.

Explore the [model](tiny_gpt/model.py), [configuration](tiny_gpt/config.py), [attention](tiny_gpt/attention.py) and [decoder block](tiny_gpt/block.py).

## Training engineering

### Optimization configuration

| Setting | Value |
| --- | --- |
| Epochs | 5 |
| Micro-batch size | 2 sequences |
| Gradient accumulation | 4 micro-batches |
| Effective batch size (full window) | 8 sequences / 2,048 targets |
| Optimizer | AdamW |
| AdamW betas | (0.9, 0.95) |
| Epsilon | 1e-8 |
| Weight decay | 0.1 for matrix parameters |
| Maximum / minimum LR | 3e-4 / 3e-5 |
| LR schedule | Linear warmup (10%) + cosine decay |
| Gradient clipping | Max L2 norm 1.0 |
| Random seed | 42 |
| Precision | BF16 forward autocast; FP32 loss |
| Early stopping | Validation loss, patience 2 by default |

The engineering choices are as important as the architecture:

| Mechanism | Why it is implemented |
| --- | --- |
| **Token-weighted gradient accumulation** | Divides accumulated gradients by the number of valid target tokens; handles partial final windows and ignored targets correctly. |
| **AdamW parameter groups** | Applies weight decay to matrix parameters while excluding one-dimensional parameters such as normalization scales and biases. |
| **Warmup + cosine decay** | Starts with a controlled learning rate, then reduces it toward the scheduled minimum. |
| **Gradient clipping** | Limits gradient norm before optimizer updates and rejects non-finite norms. |
| **BF16 mixed precision** | Uses CUDA autocast for eligible forward operations; loss is explicitly computed in FP32, with FP32 parameters and optimizer state. |
| **Held-out validation** | Evaluates token-weighted cross-entropy and perplexity in FP32 without gradient tracking or optimizer updates. |
| **Early stopping** | Tracks consecutive epochs without strict validation-loss improvement. |
| **Metrics logging** | Persists loss, perplexity, updates, throughput and peak CUDA memory per epoch. |

Core implementations: [Trainer](tiny_gpt/trainer.py) · [TrainingConfig](tiny_gpt/training_config.py) · [Optimizer](tiny_gpt/optimizer.py) · [Scheduler](tiny_gpt/scheduler.py) · [Evaluation](tiny_gpt/evaluation.py) · [Early stopping](tiny_gpt/early_stopping.py).

### Checkpoints & reproducibility

Checkpoints are saved at completed epoch boundaries, not in the middle of an accumulation window.

- **Latest checkpoint:** model and optimizer states, configuration, optimizer progress, RNG states, early-stopping status and metrics history.
- **Best checkpoint:** separate snapshot of the minimum observed validation loss.
- **Compatibility checks:** data and tokenizer SHA-256 signatures, model/training configuration, device type and total update plan must match on resume.
- **Safe persistence:** temporary-file save followed by atomic replacement; fresh runs refuse to overwrite existing outputs.
- **Resume:** restores the saved training state and rebuilds the metrics CSV from checkpoint history.

See [checkpoint implementation](tiny_gpt/checkpoint.py) and [metrics validation](tiny_gpt/metrics.py). Checkpoint files are generated locally and excluded by [.gitignore](.gitignore).

## Quick Start

Run all commands from this project's directory, not the outer repository root.

### 1. Install dependencies

Use Python 3.10+ and a compatible PyTorch installation. For GPU training, install a CUDA-enabled PyTorch build appropriate for your device before running the project installation.

```bash
git clone https://github.com/amiir-eiid/Generative-AI-Engineering-From-Scratch.git
cd "Generative-AI-Engineering-From-Scratch/03 - Training Language Models/Train a tiny GPT"
python -m pip install -e .
python -m pip install numpy datasets
```

The project pins `tokenizers==0.23.2` to preserve the BPE training API used in `prepare_data.py`.

### 2. Prepare the corpus (if not already present)

```bash
python -m scripts.download_data
python -m scripts.prepare_data --input data/raw/corpus.txt --vocab-size 8192 --val-fraction 0.1 --context-size 256
```

If the corpus or prepared files already exist, reuse them rather than overwriting them. Data preparation generates `tokenizer.json`, `train.bin`, `val.bin` and `metadata.json` under `data/day16_sample/`.

### 3. Validate dependencies and model behavior

```bash
python -m unittest discover -s Tests -v
```

To check GPU and BF16 support:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

### 4. Train the model

On a BF16-capable CUDA device, run:

```bash
python -m scripts.train --device cuda --precision bf16 --epochs 5 --micro-batch-size 2 --accumulation-steps 4 --patience 2 --checkpoint checkpoints/day20_run/latest.pt
```

For a CPU-compatible FP32 reference run:

```bash
python -m scripts.train --device cpu --precision fp32 --epochs 5 --checkpoint checkpoints/cpu_run/latest.pt
```

Use a new checkpoint directory for each fresh experiment. The GPU configuration produces `latest.pt`, `best.pt` and `metrics.csv` in `checkpoints/day20_run/`.

### 5. Evaluate the best checkpoint

```bash
python -m scripts.evaluate --device cuda --checkpoint checkpoints/day20_run/best.pt
```

Use `--device cpu` if evaluating on CPU. Reported perplexity is the exponential of mean token-level cross-entropy.

### 6. Generate text

```bash
python -m scripts.generate --device cuda --checkpoint checkpoints/day20_run/best.pt --prompt "Once upon a time" --max-new-tokens 64 --temperature 0.8 --top-k 50 --top-p 0.95 --seed 42
```

The CLI supports temperature, top-k and nucleus sampling, plus EOS-aware termination. This is a command to reproduce generation, not a fabricated sample of model output. Generated text depends on the trained checkpoint and sampling settings.

### 7. Resume an interrupted experiment

For example, plan five epochs and stop after two, then resume to the end of that same plan:

```bash
python -m scripts.train --device cuda --precision bf16 --epochs 5 --stop-after 2 --checkpoint checkpoints/resume_demo/latest.pt
python -m scripts.train --device cuda --precision bf16 --epochs 5 --resume --checkpoint checkpoints/resume_demo/latest.pt
```

Keep configuration, precision, dataset, tokenizer, device type and original total epoch plan unchanged. Resume is not equivalent to changing a completed five-epoch experiment into a longer one.

## Engineering validation

The committed [test report](results/tests.txt) records **46 tests passing** in 2.867 seconds on the reference environment.

| Test area | Verified behavior |
| --- | --- |
| Data pipeline | Tokenizer preparation, shifted targets, windows, malformed binary input |
| Architecture | Shapes, weight tying, initialization, gradient flow, parameter counts |
| Attention | Causal prefix invariance and numerical agreement with PyTorch SDPA |
| Generation | Seeds, batch handling, context limits, filtering and stopping |
| Training | Accumulation vs. full batch, final partial windows, optimizer updates |
| Checkpointing | Resume vs. uninterrupted training, pending-gradient protection |
| Evaluation | Weighted mean loss, uniform-logit perplexity, ignored targets |
| Model selection | Patience, improvement tracking, restore and best-checkpoint checks |
| Metrics | History consistency and rebuilding a CSV without duplicate epochs |

The test log includes PowerShell's stderr formatting before the tests, but the actual unittest summary reports `OK`. This is a recorded test run, not a statement that every possible training environment is validated.

```bash
python -m unittest discover -s Tests -v
```

## Repository structure

```text
Train a tiny GPT/
├── tiny_gpt/
│   ├── config.py              # Model hyperparameters
│   ├── embeddings.py          # Token and positional embeddings
│   ├── attention.py           # Causal multi-head attention
│   ├── feedforward.py          # GELU MLP
│   ├── block.py               # Transformer decoder block
│   ├── model.py               # GPT model and LM head
│   ├── generation.py          # Autoregressive sampling
│   ├── lm_data.py             # Memory-mapped token dataset
│   ├── training_config.py     # Validated training settings
│   ├── trainer.py             # Forward/backward and accumulation
│   ├── optimizer.py           # AdamW parameter groups
│   ├── scheduler.py           # Warmup and cosine decay
│   ├── checkpoint.py          # Save, restore and compatibility checks
│   ├── evaluation.py          # Validation loss and perplexity
│   ├── early_stopping.py      # Best-model selection and patience
│   └── metrics.py             # Epoch history and CSV logging
├── scripts/                   # Download, prepare, train, evaluate, generate
├── Tests/                     # Automated correctness checks
├── Experiments/               # Architecture and inference experiments
├── assets/                    # Original architecture diagrams
├── data/day16_sample/         # Prepared dataset and tokenizer
├── checkpoints/               # Local training outputs (generated)
├── results/                   # Recorded metrics and verification logs
├── pyproject.toml
└── README.md
```

## Scope & limitations

This is a deliberately small research and learning prototype, trained on a limited TinyStories subset, not a general-purpose assistant or a production-ready language model. Validation is a contiguous holdout from that local corpus, not an independent external benchmark. The training engine runs on one device; it does not implement distributed training. Inference uses a sliding context window and last-token-only projection, not a KV cache. The benchmark and test logs are environment-specific; the earlier CPU inference experiment in `results/benchmark.txt` is separate from the BF16 training results above.

Potential extensions include scaling the corpus, running a controlled FP32/BF16 comparison, measuring text-generation quality, and implementing KV caching.

## Author

**Amir Mansour** — Generative AI engineering portfolio

This project is the Day 20 milestone of my from-scratch learning journey: from implementing the internals of a Transformer to training a complete language model, evaluating it on held-out data and documenting the tradeoffs with reproducible measurements.

[GitHub](https://github.com/amiir-eiid) · [Portfolio](https://ai-portfolio-lab-84ca.sunshinyboar10.chatgpt.site/) · [Full learning repository](https://github.com/amiir-eiid/Generative-AI-Engineering-From-Scratch)

---

<div align="center">

**Build the model. Train it. Validate it. Measure what matters.**

</div>

