<div align="center">

# Byte-Level BPE — From Scratch

**Train a tokenizer on raw bytes, inspect each merge and recover the original text.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Validation](#validation)

</div>

---

| **256** | **70** | **3** | **329** |
| :---: | :---: | :---: | :---: |
| Base byte IDs | Learned merges | Special tokens | Saved vocabulary size |

## Overview

How can one tokenizer handle Arabic, English, Python code and an emoji it has never seen? Each input starts as UTF-8 bytes. A byte always has a base ID, so an unfamiliar character can be represented even when the tokenizer has never learned a convenient shortcut for it.

I built [the notebook](Notebook.ipynb) around a small example I could trace by hand. In `banana`, the byte pair `(97, 110)` occurs twice. Replacing each occurrence with one ID turns six entries into four.

![The toy merge joins a and n twice to produce IDs 98, 256, 256 and 97.](assets/byte-merge.png)

The example assigns `256` to `an`. In the [saved multilingual vocabulary](tokenizer.json), ID `256` instead represents the bytes `(216, 167)` for the Arabic letter **ا**. A token ID only has meaning alongside the vocabulary that produced it.

## Architecture

| Stage | What happens | Why it matters |
| --- | --- | --- |
| Split | The default pattern `\s+\|\S+` separates runs of whitespace and non-whitespace. | Spaces and indentation survive. A merge cannot cross a chunk boundary. |
| Train | Count pairs inside chunks, weighted by chunk frequency. Break frequency ties by the smaller pair of IDs. | Repeated chunks contribute their full count. Ties resolve consistently. |
| Merge | Replace non-overlapping matches left to right. Store the concatenated bytes under a fresh ID. | Every new entry can be reconstructed from two earlier ones. |
| Encode | Apply the lowest-ranked available merge first, then repeat. | Inference reuses the learned rules without changing them. |
| Decode | Concatenate the byte strings, then decode UTF-8 once. | A token can contain only part of a multibyte character. |

**Why 329 when the training target is 350?** The budget allows up to 91 merges after reserving three special tokens. With `min_frequency=2`, training stops after 70 merges because no remaining pair qualifies. On the training text, that takes the sequence from 458 bytes to 206 tokens before special tokens.

| ID range | Meaning |
| --- | --- |
| 0–255 | One raw byte per ID |
| 256–325 | Learned byte sequences in merge order |
| 326 / 327 / 328 | `<BOS>` / `<EOS>` / `<PAD>` |

## Quick start

Start in this folder. The tokenizer itself uses the Python standard library. The final analysis cells use pandas and Matplotlib, and the embedding example uses PyTorch.

```bash
python -m pip install jupyterlab pandas matplotlib torch
python -m jupyterlab Notebook.ipynb
```

Run the notebook in order through the definition of `load_tokenizer`. **Skip the save call containing the local Windows drive path** to keep the supplied vocabulary intact. For a new export, use `save_tokenizer(tokenizer, "my_tokenizer.json")`.

In a new cell, load the supplied file and check the full round trip.

```python
tok = load_tokenizer("tokenizer.json")
text = "أنا بحب Generative AI 🚀"
ids = tok.encode(text)
assert tok.decode(ids) == text
assert len(ids) == 20
print(tok.vocab_size, len(tok.merges))  # 329 70

wrapped = tok.encode(text, add_bos=True, add_eos=True)
assert (wrapped[0], wrapped[-1]) == (326, 327)
assert tok.decode(wrapped) == text
```

The early standalone `encode` sketch uses `merge` where it needs the `merges` dictionary. Use `tok.encode` from the class for the working implementation.

To train a separate instance, run the cell defining `training_text` and then use `ByteBPETokenizer().train(training_text, vocab_size=350, min_frequency=2)`. The JSON stores the merge rules and special IDs. Training history is available on the freshly trained instance.

## Evaluation

![The chart compares UTF-8 byte counts and BPE token counts on ten notebook examples.](assets/token-counts.png)

| Category | Strings | UTF-8 bytes | Token IDs | Reduction |
| --- | ---: | ---: | ---: | ---: |
| English | 3 | 82 | 55 | 32.9% |
| Arabic | 3 | 137 | 49 | 64.2% |
| Code | 2 | 67 | 55 | 17.9% |
| Mixed | 2 | 72 | 41 | 43.1% |
| **Total** | **10** | **358** | **200** | **44.1%** |

All ten samples round-trip exactly. The reduction measures the number of IDs relative to one ID per UTF-8 byte. Arabic starts with more bytes per letter in these examples, and the small training corpus contains related phrases. These numbers describe this sample only.

## Validation

The notebook checks 11 round trips covering repeated spaces, tabs, newlines, code, emoji, Chinese, Arabic, empty strings and literal special-token text. Separate assertions check BOS/EOS handling, unchanged vocabulary during encoding and rejection of an unknown ID.

**Integration boundary.** The final cell maps ten IDs into a tensor of shape `[1, 10, 128]`. A downstream model must use the same ID mapping at training and inference. The 329-entry vocabulary here and Tiny GPT's default 8,192-entry configuration are separate experiments.

---

**Transformer series** · **Byte-level BPE** · [Embeddings and position](../Embeddings%20%26%20positional_encoding/) · [Causal attention](../Self-attention%20and%20causal%20mask/) · [Decoder blocks](../Decoder%20blocks%20and%20normalization/) · [Text generation](../Logits%2C%20Stoftmax%20%26%20Decoding/) · [Tiny GPT](../Tiny-GPT%20Language%20Model/)

Built by [Amir Mansour](https://github.com/amiir-eiid) as part of [Generative AI from Scratch](../../).
