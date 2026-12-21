<div align="center">

# Transformer Decoder Blocks — From Scratch

**Follow the residual stream through RMSNorm, rotary causal attention and a gated feed-forward network.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Feed-forward design](#feed-forward-design) · [Engine status](#engine-status)

</div>

---

| **128** | **4** | **32** | **352** |
| :---: | :---: | :---: | :---: |
| Hidden width | Heads per block | Features per head | SwiGLU width |

## Overview

A decoder block needs to exchange information between tokens while keeping the same shape for the next block. Attention mixes information across positions. The feed-forward network transforms each token independently. Both add their updates to the residual stream.

This folder contains two versions. The [decoder notebook](Decoder_Block.ipynb) demonstrates one block and includes a saved causality check. The [stack prototype](Transformer%20Decoder%20Engine/model.py) extends that design to multiple independent layers, a final RMSNorm and explicit padding handling.

> **Start with the notebook.** The dimensions above describe its worked example. The standalone stack has three integration issues listed under [Engine status](#engine-status). Its test expectations are documented separately from the notebook results.

## Architecture

![The block first adds a causal attention update to x, then adds the SwiGLU update to the intermediate residual h.](assets/decoder-paths.png)

With dropout disabled, the two updates can be written in pseudocode as

```python
h = x + attention(norm1(x), causal=True)
y = h + ffn(norm2(h))
```

The input to each branch is normalized before the transformation. Each addition has a direct path from the original branch input. In the worked example, two sequences of ten tokens enter and leave the block with shape `[2, 10, 128]`.

| Component | What to inspect |
| --- | --- |
| [LayerNorm](LayerNorm_From_Scratch.ipynb) | Subtract the per-token mean, divide by the standard deviation with epsilon, then apply learned scale and bias. |
| [RMSNorm](RMSNorm_From_Scratch.ipynb) | Scale by the inverse root mean square with epsilon. The learned scale has one value per feature. |
| [Activation functions and FFNs](FFN%20%26%20Activation_Functions.ipynb) | Compare ReLU, GELU, SiLU and the two branches of SwiGLU. |
| [Decoder assembly](Decoder_Block.ipynb) | Pass normalized states through the sibling attention engine and test the residual additions. |

## Quick start

From this folder, install the [engine requirement](Transformer%20Decoder%20Engine/requirements.txt) and launch Jupyter. Keep the adjacent [attention project](../Self-attention%20and%20causal%20mask/) in the same `02-transformer` directory.

```bash
python -m pip install -r "Transformer Decoder Engine/requirements.txt" jupyterlab
python -m jupyterlab Decoder_Block.ipynb
```

The notebook imports the attention engine through a machine-specific Windows path. With the notebook kernel running in this folder, replace that path setup in the first code cell with the following. Keep the other imports.

```python
from pathlib import Path
import sys

engine = (Path.cwd().parent / "Self-attention and causal mask"
          / "Attention Engine From Scratch")
assert (engine / "attention_engine" / "torch_engine.py").is_file()
sys.path.insert(0, str(engine))
from attention_engine.torch_engine import AttentionEngine
```

Run the cells defining `DecoderConfig`, `SwiGLU` and `DecoderBlock`. Then change just the last two positions and check the first four.

```python
torch.manual_seed(42)
cfg = DecoderConfig(d_model=128, num_heads=4, hidden_dim=352, dropout=0.0)
block = DecoderBlock(cfg).eval()
x = torch.randn(1, 6, 128)
changed = x.clone()
changed[:, 4:] = torch.randn_like(changed[:, 4:])

with torch.no_grad():
    a, b = block(x), block(changed)
assert a.shape == x.shape
torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=1e-5)
```

Creating one `DecoderBlock` evaluates one block, regardless of the `num_layers` setting. The separate `DecoderStack` class is responsible for repeating layers.

## Feed-forward design

![SwiGLU sends a 128-feature input through two 352-feature branches. SiLU gates one branch before elementwise multiplication and projection back to 128.](assets/swiglu.png)

The gate computes `SiLU(W_gate x)`. It scales the values from the up projection feature by feature. The down projection then returns the result to the residual width.

| Four-block stack at width 128 | GELU | SwiGLU |
| --- | ---: | ---: |
| Intermediate width | 512 | 352 |
| FFN weights per block | 131,072 | 135,168 |
| Attention weights per block | 65,536 | 65,536 |
| RMSNorm weights per block | 256 | 256 |
| Final RMSNorm | 128 | 128 |
| **Calculated trainable parameters** | **787,584** | **803,968** |

The GELU path uses two bias-free projections with width `4 × dim`. SwiGLU uses three projections and reads `hidden` from the configuration. These totals count the decoder stack alone. Embeddings and the vocabulary head would add their own parameters.

## Engine status

The [test suite](Transformer%20Decoder%20Engine/test_decoder.py) specifies seven checks, including prefix invariance, padding, backend agreement, gradient flow and parameter counts. The [demo](Transformer%20Decoder%20Engine/demo.py) compares the two FFNs. Before running either against the current [model.py](Transformer%20Decoder%20Engine/model.py), address the following dependencies.

| Location | Required change |
| --- | --- |
| Attention import | The file uses `sys` before importing it. Import `sys` and resolve the sibling engine from `Path(__file__).resolve().parents[2]` instead of the local drive path. |
| Configuration | The class is named `config`. Both the tests and demo import `Config`. Use the same capitalization throughout. |
| Attention call | Pass the normalized tensor `self.norm1(x)` as the first argument to attention. The current call passes the module itself. |

For the script import, place this setup above the attention import in `model.py`. It resolves the same engine from any working directory.

```python
from pathlib import Path
import sys

engine = (Path(__file__).resolve().parents[2] / "Self-attention and causal mask"
          / "Attention Engine From Scratch")
sys.path.insert(0, str(engine))
```

After all three changes, run the following from this README's folder.

```bash
cd "Transformer Decoder Engine"
python -m unittest -v test_decoder
python demo.py
```

The stack expects floating-point hidden states and an optional boolean mask of shape `[B, T]`. A true entry marks a valid token. The stack clears padded rows at entry and exit. Training code still needs to ignore padded targets when computing loss.

[Original decoder diagram](Decoder%20Digram.png) · [Stack reference notes](Transformer%20Decoder%20Engine/README.md)

---

**Transformer series** · [Byte-level BPE](../ByteBPE-Building-a-Tokenizer-from-Scratch/) · [Embeddings and position](../Embeddings%20%26%20positional_encoding/) · [Causal attention](../Self-attention%20and%20causal%20mask/) · **Decoder blocks** · [Text generation](../Logits%2C%20Stoftmax%20%26%20Decoding/) · [Tiny GPT](../Tiny-GPT%20Language%20Model/)

Built by [Amir Mansour](https://github.com/amiir-eiid) as part of [Generative AI from Scratch](../../).
