<div align="center">

# Embeddings & Positional Encoding

**Learn word vectors with skip-gram, then isolate how position changes attention.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-285682?style=flat-square&logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Quick start](#quick-start) · [Results](#results) · [Position experiments](#position-experiments)

</div>

---

| **33** | **32** | **270** | **16** |
| :---: | :---: | :---: | :---: |
| Training sentences | Unique words | Center–context pairs | Embedding dimensions |

## Overview

In the training corpus, `cat`, `dog` and `rabbit` all eat food, drink water and sleep. Can the model discover that similarity from the neighboring words alone? And once each word has a vector, what distinguishes **dog bites man** from **man bites dog**?

These three notebooks separate the questions so each experiment changes one thing at a time.

| Notebook | Experiment | What to inspect |
| --- | --- | --- |
| [01 · Trainable embeddings](Trainable_Embeddings.ipynb) | Train a skip-gram network on animals, vehicles and programming languages. | Nearest neighbors, training loss and the original vs. trained vectors. |
| [02 · Position fundamentals](Positional_Encoding_Fundamentals.ipynb) | Reverse a three-word sentence under different attention rules. | Which outputs still follow the same permutation? |
| [03 · Sinusoids and RoPE](Positional_Encoding_and_RoPE.ipynb) | Build a sinusoidal table and rotate pairs of query and key coordinates. | Frequency, vector length and relative offsets. |

## Architecture

![The center word cat selects row 5 from a 32 by 16 table. A bias-free linear layer scores all 32 possible context words.](assets/skip-gram.png)

For each center word, the notebook creates one training pair for each neighbor up to two places away, stopping at sentence boundaries. Both directions count. `cat eats food` therefore produces six ordered pairs.

| Component | Configuration |
| --- | --- |
| Input / target | Two integer tensors of shape `[270]` |
| Embedding table | 32 rows × 16 features = 512 weights |
| Context classifier | 16 input features, 32 output scores, no bias = 512 weights |
| Objective | Full-vocabulary cross-entropy for one context word per example |
| Training | Adam, learning rate 0.02, batch size 32, 200 epochs, seed 42 |

Only the input table is used for the cosine similarity comparisons. This network predicts nearby words on either side of the center. It has access to a different training signal than a causal next-token model.

## Quick start

Launch Jupyter from this folder and run each notebook in order in its own kernel.

```bash
python -m pip install jupyterlab numpy pandas matplotlib scikit-learn torch
python -m jupyterlab
```

After training, add a cell to compare the nearest neighbors of the same query.

```python
for table in (initial_embeddings, trained_embeddings):
    print(most_similar("cat", table, top_k=2))
assert len(pairs) == 270
assert sum(p.numel() for p in model.parameters()) == 1024
```

## Results

| Neighbor of `cat` | Initial cosine | Trained cosine |
| --- | ---: | ---: |
| `dog` | −0.0283 | 0.9550 |
| `rabbit` | 0.2385 | 0.9094 |

The saved run starts with `drinks` and `sleeping` as the closest neighbors. After training, `dog` and `rabbit` take their place. This corpus deliberately repeats contexts, so the result demonstrates the effect of shared neighbors on a small vocabulary.

**Why does the loss stay above zero?** The same center word has several valid targets. On these pairs the empirical conditional entropy is **1.6498 nats**. The recorded final epoch loss is **1.7009 nats**. The first number is a lower bound for a predictor that only sees the center ID. The second averages losses while the optimizer is updating the model.

## Position experiments

Reverse the three words, then undo that permutation when comparing the outputs. The largest absolute difference reveals whether changing order did anything beyond moving the output rows.

| Attention setup | Maximum difference | Interpretation |
| --- | ---: | --- |
| Full attention without positions | 0.0000 | Output rows follow the word permutation exactly. |
| Add a fixed vector at each position | 0.4958 | Moving a word changes its input vector. |
| Causal attention without positions | 0.5989 | Moving a word changes the prefix it can read. |

![Queries and keys at positions 2 and 5 have the same rotary dot product as positions 102 and 105.](assets/rotary-offset.png)

Sinusoidal encoding supplies a vector to add to each input. Rotary position embeddings (RoPE) instead rotate coordinate pairs inside queries and keys. Run this after defining `rope_numpy` in the third notebook.

```python
q = np.array([1., 0., 0.5, 0.8])
k = np.array([0.4, 0.9, 0.7, 0.2])
def score(a, b):
    return rope_numpy(q, a) @ rope_numpy(k, b)

np.testing.assert_allclose(score(2, 5), score(102, 105), atol=1e-12)
np.testing.assert_allclose(np.linalg.norm(rope_numpy(q, 2)), np.linalg.norm(q))
```

Shifting both positions preserves their relative offset and dot product. This property applies to the rotated pair before masking and softmax. The helper accepts one even-width vector at a time. The attention engine extends it to batches and multiple heads.

---

**Transformer series** · [Byte-level BPE](../ByteBPE-Building-a-Tokenizer-from-Scratch/) · **Embeddings and position** · [Causal attention](../Self-attention%20and%20causal%20mask/) · [Decoder blocks](../Decoder%20blocks%20and%20normalization/) · [Text generation](../Logits%2C%20Stoftmax%20%26%20Decoding/) · [Tiny GPT](../Tiny-GPT%20Language%20Model/)

Built by [Amir Mansour](https://github.com/amiir-eiid) as part of [Generative AI from Scratch](../../).
