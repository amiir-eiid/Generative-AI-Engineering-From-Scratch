<h1 align="center">Generative AI from Scratch</h1>

<p align="center">
  <strong>From classifying Arabic reviews to building my own language model in PyTorch.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-306998?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&amp;logo=jupyter&amp;logoColor=white">
</p>

<p align="center">
  <a href="#where-i-started">My story</a> &nbsp;·&nbsp;
  <a href="#projects-so-far">Explore the code</a> &nbsp;·&nbsp;
  <a href="#inside-attention">Inside attention</a> &nbsp;·&nbsp;
  <a href="#the-road-ahead">Roadmap</a>
</p>

## Where I started

Take a review like **«الفندق كان ممتاز»** (*The hotel was excellent*). In my first Arabic NLP project, I wanted a model to classify reviews like this as positive or negative.

Then I started wondering what would happen if I stopped at **«الفندق كان…»** (*The hotel was…*). **How would a model decide what to write next?**

I'm [Amir Mansour](https://github.com/amir-4). I started with data analysis, then studied machine learning, deep learning and NLP. While working with **105,698 Arabic hotel reviews**, I found identical text with opposite sentiment labels because the ratings differed. I learned to look at the examples behind the numbers.

> **From five sentences to four decoder blocks.** I started by counting words. Now I'm working on [Tiny GPT](#where-i-am-now). This is where I document each step, from the notebooks where I work out an idea to the code and tests I use to check it.

## Projects so far

In my [first notebook](01-language-modeling/Bigram-Text-Generator.ipynb), `AI` and `Python` were equally likely after `love`. Give the model one more word of context, `I love`, and `AI` wins with **two out of three** examples. I could check the counts by hand. My next question was whether a neural network could learn the same pattern.

| Stage | What I wanted to figure out | What I built |
| :--- | :--- | :--- |
| **01 · Language modeling** | What changes when the model sees more context? | [N-grams and a neural bigram model](01-language-modeling/Bigram-Text-Generator.ipynb) |
| **02 · Tokenization** | Can I turn mixed Arabic and English into IDs and recover every character? | [Byte-level BPE tokenizer](02-transformer/ByteBPE-Building-a-Tokenizer-from-Scratch/Notebook.ipynb) and [saved merge rules](02-transformer/ByteBPE-Building-a-Tokenizer-from-Scratch/tokenizer.json) |
| **02 · Embeddings** | How can the model represent both a word and its position? | [Skip-gram embeddings](02-transformer/Embeddings%20%26%20positional_encoding/Trainable_Embeddings.ipynb), [sinusoidal positions and RoPE](02-transformer/Embeddings%20%26%20positional_encoding/Positional_Encoding_and_RoPE.ipynb) |
| **03 · Attention** | How do I let each token use its history without seeing the future? | Multi-head attention in [NumPy](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/attention_engine/numpy_engine.py) and [PyTorch](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/attention_engine/torch_engine.py) |
| **03 · Decoder blocks** | How do I combine attention and a feed-forward layer? | [Decoder prototype](02-transformer/Decoder%20blocks%20and%20normalization/Transformer%20Decoder%20Engine/model.py) with residual connections, RMSNorm and SwiGLU · [Architecture diagram](02-transformer/Decoder%20blocks%20and%20normalization/Decoder%20Digram.png) |
| **04 · Text generation** | How do I pick the next token and know when to stop? | [LM head](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/LM_Head.ipynb) and [generation loop](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/Text%20Generation%20Engine%20From%20Scratch/generation.py) with temperature, top-k and top-p sampling |

I tested the tokenizer on **«أنا بحب Generative AI 🚀»**. It took 20 token IDs to represent the sentence. Decoding them gave me the original Arabic, English, spaces and emoji back exactly.

[Browse the language models](01-language-modeling) · [Browse the Transformer components](02-transformer)

## Inside attention

Here are two heads from my [attention experiment](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch). Each row shows where one token looks. Darker blue means a higher attention weight.

<p align="center">
  <img src="02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/Images/Attention_Head%201.png" width="48%" alt="Attention head 1. Row 8 puts most of its weight on position 7. Positions above the diagonal are masked.">
  <img src="02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/Images/Attention_Head%204.png" width="48%" alt="Attention head 4. Row 8 puts nearly all its weight on position 7. Earlier rows give no weight to future tokens.">
</p>

**Look at the red squares.** Both heads focus on position 7 when processing position 8. Head 4 concentrates more of its weight there. The blank triangle above the diagonal shows where the causal mask blocks access to future tokens.

To check for leaks, my [gradient test](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/Tests/test_gradients.py) computes a loss from just the first three outputs. The gradients for all later inputs should be zero.

<details>
<summary><strong>Compare the implementations and see the timings</strong></summary>

I [copy the same weights](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/Tests/test_equivalence.py) into both engines and compare the outputs with and without padding, causal masking and rotary positions. I also check my PyTorch implementation against PyTorch's built-in scaled dot-product attention (SDPA).

| Input length | Manual attention | PyTorch SDPA |
| ---: | ---: | ---: |
| 64 tokens | 0.858 ms | 0.591 ms |
| 1,024 tokens | 2.696 ms | 0.879 ms |

These are median times from one run with a batch of one, eight heads and a model width of 256. I used five warm-up calls and timed 20 calls per setting. At 1,024 tokens the manual version took about three times as long on this setup.

[Benchmark script](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/experiments/benchmark.py) · [All five sequence lengths](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/attention_benchmark.csv)

</details>

## From scores to sentences

What happens when one prompt finishes before the other? I wrote a [test with fixed predictions](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/Text%20Generation%20Engine%20From%20Scratch/test_generation.py) so I could work out the expected result on paper.

| Prompt | Step 1 | Step 2 | Step 3 |
| :--- | :--- | :--- | :--- |
| I drink | water | `<EOS>` | `<PAD>` |
| I study | machine | learning | `<EOS>` |

The first sequence ends a step early. On the last call, the model only processes the second sequence. The padding token keeps the returned rows the same length.

<details>
<summary><strong>Run the generation tests</strong></summary>

With Python and PyTorch installed, run these commands from the repository root.

```sh
cd "02-transformer/Logits, Stoftmax & Decoding/Text Generation Engine From Scratch"
python -m unittest -v test_generation
```

The tests use a small deterministic model and require no downloaded weights. They also cover context limits, sampling with a fixed seed and invalid inputs.

</details>

### Where I am now

I'm testing a separate prototype called **Tiny GPT**. During generation, I need the next token. Why compute vocabulary scores for every position when I only use the last one?

On this **5.31M-parameter** model, scoring only the last position brought median forward time from **104.0 ms to 67.4 ms** in one CPU benchmark. I timed 20 calls per version with one CPU thread and two 256-token inputs. I used random weights and synthetic token IDs. Training and evaluation on real text are still ahead.

## The road ahead

To picture where this could lead, go back to those Arabic reviews. If someone asks **«الناس كانت بتشتكي من إيه في الفندق ده؟»** (*What were guests complaining about at this hotel?*), could I answer in Arabic and point to the reviews behind each claim?

Here are the remaining stages of my roadmap, with one possible experiment for each.

| Stage | Topic | What I want to try |
| :--- | :--- | :--- |
| **05** | Prompt engineering and LLM APIs | Extract complaints and supporting quotes as structured data. |
| **06** | Vector databases and semantic search | Find reviews that describe the same problem in different words. |
| **07** | Retrieval-augmented generation | Answer questions using retrieved reviews and cite the evidence. |
| **08** | Evaluation and guardrails | Check each citation and test what happens when evidence is missing. |
| **09** | Fine-tuning and model adaptation | Compare a LoRA adapter with a prompted baseline on Arabic examples. |
| **10** | Inference and optimization | Measure how caching and quantization affect latency and memory. |
| **11** | Diffusion and multimodal AI | Explore image denoising, then compare image and text representations. |
| **12** | Deployment and LLMOps | Serve a model through an API and monitor errors, cost and latency. |
| **13** | Agentic AI | Give an assistant search tools and test when it chooses to use them. |
| **14** | AI system design | Design for privacy, reliability and growth as the collection expands. |

I'll keep the notebooks, experiments and tests here and link larger standalone projects as I publish them.

<details>
<summary><strong>Courses, papers and documentation I use</strong></summary>

- **Foundations** · [Neural Networks from Zero to Hero](https://karpathy.ai/zero-to-hero.html) · [Stanford CS224N](https://web.stanford.edu/class/cs224n/) · [Hugging Face LLM Course](https://huggingface.co/learn/llm-course)
- **Transformers** · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- **Retrieval and adaptation** · [The original RAG paper](https://arxiv.org/abs/2005.11401) · [LoRA](https://arxiv.org/abs/2106.09685)
- **Building applications** · [Full Stack Deep Learning](https://fullstackdeeplearning.com/) · [OpenAI documentation](https://platform.openai.com/docs/)

</details>

---

<p align="center">
  <a href="https://github.com/amir-4">Amir Mansour</a> &nbsp;·&nbsp;
  <a href="https://github.com/amir-4/generative-ai-from-scratch/issues">Questions and feedback</a> &nbsp;·&nbsp;
  <a href="#where-i-started">Back to the story</a>
</p>
