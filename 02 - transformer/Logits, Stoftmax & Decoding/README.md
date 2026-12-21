<div align="center">

# Logits, Softmax & Decoding

**Turn vocabulary scores into token IDs and stop each sequence independently inside a batch.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

[Overview](#overview) · [Generation loop](#generation-loop) · [Quick start](#quick-start) · [Sampling](#sampling) · [API contract](#api-contract) · [Validation](#validation)

</div>

---

| **4** | **2** | **7** | **32** |
| :---: | :---: | :---: | :---: |
| Concept notebooks | Engine functions | Unit tests | Default new-token limit |

## Overview

One prompt ends with `water`. The other still needs `learning`. How can the first sequence stop while the second keeps generating?

This project separates two decisions. [`select_next_token`](Text%20Generation%20Engine%20From%20Scratch/generation.py) chooses one vocabulary ID for each active row. [`generate`](Text%20Generation%20Engine%20From%20Scratch/generation.py) manages the context window, model calls, stopping rules and output lengths. The included demo uses a fixed transition table, so its expected behavior can be checked by hand.

## Generation loop

![Two prompts enter the model. The first ends after water and EOS, while the second continues to machine, learning and EOS. Only the second row needs the third model call.](assets/batch-stopping.png)

| Step | Model input | What happens |
| --- | --- | --- |
| 1 | `[2, 2]` | Both prompts have two IDs. The model adds `water` and `machine`. |
| 2 | `[2, 3]` | The first row emits EOS. The second emits `learning`. |
| 3 | `[1, 3]` | Only the second row runs again. Its three-token window contains `study machine learning`. |

The result contains both prompts and their continuations. The first length is **4** and the second is **5**. Lengths count the terminating EOS and exclude padding inserted after completion.

## Quick start

From the directory containing this README, run the example with Python and PyTorch. No model checkpoint or tokenizer download is needed.

```bash
cd "Text Generation Engine From Scratch"
python -m pip install torch
python test_generation.py
```

The script prints the decoded demo rows before running its tests. To inspect the returned tensors, run the following from that same engine directory.

```python
from generation import generate
from test_generation import Demo, prompts

model = Demo()
ids, lengths = generate(
    model, prompts, context_size=3, eos_id=1, pad_id=0, do_sample=False
)

assert ids.tolist() == [[2, 3, 5, 1, 0], [2, 4, 6, 7, 1]]
assert lengths.tolist() == [4, 5]
assert model.calls == [(2, 2), (2, 3), (1, 3)]
```

## Sampling

A logit is a score for a vocabulary entry. The model supplies the scores. The decoding policy controls which entries remain eligible and how a token is selected.

| Control | Behavior in the engine |
| --- | --- |
| Greedy | `do_sample=False` or `temperature=0` selects the maximum score directly. |
| Top-k | Keep the highest `k` scores per row and preserve their original vocabulary indices. |
| Temperature | Subtract the row maximum and divide by a positive temperature. Smaller values sharpen the distribution. |
| Top-p | Sort the remaining candidates and keep the shortest prefix whose cumulative probability reaches `p`. |
| Sampling | Normalize the retained logits, draw with `torch.multinomial` and map the result back to a vocabulary ID. |

![At top-p 0.75, token 2 contributes 50 percent and token 1 adds 35 percent. Token 0 falls outside the retained set.](assets/top-p.png)

**Why keep the token that crosses the threshold?** The first candidate covers only 0.50 of the mass. Dropping the second would leave too little. With both retained, the mass is 0.85 and the two sampling probabilities become 0.50 / 0.85 and 0.35 / 0.85.

```python
import torch
from generation import select_next_token

logits = torch.tensor([[0.15, 0.35, 0.50]]).log()
choice = select_next_token(
    logits, top_p=0.75, generator=torch.Generator().manual_seed(8)
)
assert choice.shape == (1, 1)
assert choice.item() in {1, 2}
```

When both filters are enabled, the engine applies top-k first. The top-p threshold then refers to the distribution over those remaining candidates.

## API contract

| Input or output | Contract |
| --- | --- |
| `input_ids` | Nonempty `torch.long` tensor `[B, T]`. Supply equal-length unpadded prompts. |
| `model(context)` | Return floating-point logits `[active_rows, window_length, vocabulary_size]`. The engine selects the final position. |
| `context_size` | Positive integer. Only the most recent IDs go into the next model call. |
| `max_new_tokens` | Nonnegative integer per row. Zero returns the original prompts. |
| `eos_id`, `pad_id` | EOS is optional. PAD defaults to 0. Use IDs within the model vocabulary. |
| `seed` | Optional seed for a device-local sampling generator. |
| Return value | A rectangular ID tensor and a per-row length tensor. Slice `ids[i, :lengths[i]]` to discard added padding. |

Generation runs in inference mode and restores the model's previous training state. The loop recomputes the active window on each step. It has no KV cache or input padding mask. It checks newly generated tokens for EOS.

## Validation

Run `python -m unittest -v test_generation` from the engine directory. The [seven tests](Text%20Generation%20Engine%20From%20Scratch/test_generation.py) cover different stopping times, token limits, zero-step generation, combined filters, the nucleus boundary, seed repeatability and invalid inputs.

| Notebook | Focus |
| --- | --- |
| [Language model head](LM_Head.ipynb) | Project hidden features onto vocabulary scores. |
| [Stable softmax](Softmax_from_Scratch.ipynb) | Subtract the maximum before exponentiation and compare with PyTorch. |
| [Temperature](Temperature.ipynb) | Hold five logits fixed while changing the temperature from 0.1 to 5.0. |
| [Decoding strategies](Decoding_Startegies.ipynb) | Inspect greedy choice, top-k masking and the top-p boundary. |

**Notebook caveat.** The optional `last_token_only=True` branch in the LM head notebook reads `logits` before assigning it. To project only the final state, slice `hidden_states[:, -1:, :]` before the projection. For the standalone generation loop above, keep full-window output because the engine validates its time dimension.

[Original generation diagram](Text%20Generation%20Engine%20From%20Scratch/mermaid-diagram.png) · [Engine source](Text%20Generation%20Engine%20From%20Scratch/generation.py)

---

**Transformer series** · [Byte-level BPE](../ByteBPE-Building-a-Tokenizer-from-Scratch/) · [Embeddings and position](../Embeddings%20%26%20positional_encoding/) · [Causal attention](../Self-attention%20and%20causal%20mask/) · [Decoder blocks](../Decoder%20blocks%20and%20normalization/) · **Text generation** · [Tiny GPT](../Tiny-GPT%20Language%20Model/)

Built by [Amir Mansour](https://github.com/amiir-eiid) as part of [Generative AI from Scratch](../../).
