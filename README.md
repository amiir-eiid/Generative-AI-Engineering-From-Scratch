<h1 align="center">Generative AI from Scratch</h1>

<p align="center">
  <strong>My 16-week roadmap for learning generative AI engineering</strong><br>
  From predicting the next token to deploying and evaluating AI systems.
</p>

<p align="center">
  <img alt="112-day roadmap" src="https://img.shields.io/badge/Roadmap-112_days-2563EB?style=flat-square">
  <img alt="Python" src="https://img.shields.io/badge/Python-306998?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&amp;logo=jupyter&amp;logoColor=white">
</p>

## Project guides

- [01 - language-modeling](01%20-%20language-modeling/) Compare count-based and neural bigrams.
- [02 - transformer](02%20-%20transformer/) Build a tokenizer, attention layers, decoding and Tiny GPT.
- [03 - Training Language Models](03%20-%20Training%20Language%20Models/) Prepare data, train a decoder and interpret validation loss.
- [04 - LLM API Fundamentals](04%20-%20LLM%20API%20Fundamentals/) Evaluate prompt strategies and validate structured Arabic review analysis.

## The roadmap

I'm [Amir Eid](https://github.com/amir-4). After studying data analysis, machine learning, deep learning and NLP, I wanted to understand the whole process behind a generative AI system. **How does a model learn to generate text? What does it take to turn that model into a service people can rely on?**

This repository follows my progress from the first Python implementation to a deployed application. Each week pairs a set of concepts with something I can build and test.

| Weeks | Focus | What I want to be able to do |
| :---: | :--- | :--- |
| **01–03** | [Language models](#language-models) | Build and train a small Transformer from scratch. |
| **04–08** | [LLM applications and RAG](#llm-applications-and-rag) | Retrieve evidence, generate answers and check their accuracy. |
| **09–11** | [Fine-tuning, inference and multimodal AI](#fine-tuning-inference-and-multimodal-ai) | Decide when to adapt a model, optimize it or use another modality. |
| **12–16** | [Production systems and agents](#production-systems-and-agents) | Deploy a service, monitor it and give an assistant controlled access to tools. |

> **Current focus · Week 02**  
> I've worked through tokenization, embeddings, attention and sampling. I'm now assembling a tiny Transformer decoder. Next I'll train it on text and track validation loss and perplexity.

## Language models

**Weeks 01–03** · How does a sequence of words become a prediction for the next token?

| Week | What I'm studying | Practical milestone |
| :---: | :--- | :--- |
| **01** | **Generative AI foundations** · Probability, sampling, model families, training, inference and hallucinations | Compare count-based and neural [bigram models](01-language-modeling/Bigram-Text-Generator.ipynb). |
| **02** | **Transformer internals** · Byte-pair encoding, embeddings, position, causal attention, normalization, logits and decoding | Assemble a small decoder and check that earlier tokens can't see future ones. |
| **03** | **Language model training** · Data cleaning, next-token prediction, cross-entropy, gradients and validation | Train Tiny GPT and compare validation loss and generated samples across checkpoints. |

<details>
<summary><strong>Explore the notebooks, implementations and tests</strong></summary>

Follow a piece of text through the model, one component at a time.

1. **Text to tokens** · [Byte-level BPE tokenizer](02-transformer/ByteBPE-Building-a-Tokenizer-from-Scratch/Notebook.ipynb)
2. **Tokens to vectors** · [Trainable embeddings](02-transformer/Embeddings%20%26%20positional_encoding/Trainable_Embeddings.ipynb) and [positional encoding and RoPE](02-transformer/Embeddings%20%26%20positional_encoding/Positional_Encoding_and_RoPE.ipynb)
3. **Attention** · [NumPy implementation](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/attention_engine/numpy_engine.py), [PyTorch implementation](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/attention_engine/torch_engine.py) and [equivalence tests](02-transformer/Self-attention%20and%20causal%20mask/Attention%20Engine%20From%20Scratch/Tests/test_equivalence.py)
4. **Decoder blocks** · [Architecture diagram](02-transformer/Decoder%20blocks%20and%20normalization/Decoder%20Digram.png) and [decoder prototype](02-transformer/Decoder%20blocks%20and%20normalization/Transformer%20Decoder%20Engine/model.py)
5. **Next-token selection** · [Language model head](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/LM_Head.ipynb), [generation loop](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/Text%20Generation%20Engine%20From%20Scratch/generation.py) and [sampling tests](02-transformer/Logits%2C%20Stoftmax%20%26%20Decoding/Text%20Generation%20Engine%20From%20Scratch/test_generation.py)

</details>

## LLM applications and RAG

**Weeks 04–08** · When an answer is wrong, did the system retrieve the wrong evidence or misread the right evidence?

| Week | What I'm studying | Practical milestone |
| :---: | :--- | :--- |
| **04** | **LLM applications** · Local and hosted models, APIs, prompting, structured outputs and validation | Build a review summarizer that returns a consistent format. |
| **05** | **Semantic search** · Embeddings, vector indexes, metadata filters and retrieval metrics | Build Arabic semantic search and measure which relevant results appear near the top. |
| **06** | **Retrieval-augmented generation (RAG)** · Ingestion, chunking, retrieval, citations and source quality | Build a document Q&A system that cites its sources and says when evidence is missing. |
| **07** | **Advanced RAG** · Query rewriting, hybrid search, reranking and context selection | Compare the new pipeline with a baseline on the same questions. |
| **08** | **Evaluation and safety** · Factuality, human and model grading, privacy and prompt injection | Build a regression suite that catches failures when the system changes. |

## Fine-tuning, inference and multimodal AI

**Weeks 09–11** · How do I choose a model for the task, the input and the compute budget?

| Week | What I'm studying | Practical milestone |
| :---: | :--- | :--- |
| **09** | **Fine-tuning** · Instruction data, supervised fine-tuning, LoRA, QLoRA and preference alignment | Compare a small model before and after tuning on held-out examples. |
| **10** | **Inference optimization** · Quantization, KV caching, batching and model routing | Benchmark local and hosted inference on latency, throughput and cost. |
| **11** | **Multimodal generation** · Vision-language models, VAEs, GANs, diffusion and audio | Build a multimodal prototype and evaluate how well it handles each input type. |

## Production systems and agents

**Weeks 12–16** · What happens when a service gets busy, a tool fails or an answer needs human approval?

| Week | What I'm studying | Practical milestone |
| :---: | :--- | :--- |
| **12** | **Software engineering** · FastAPI, typed schemas, testing, Docker and retries | Package an LLM service with a tested API. |
| **13** | **LLMOps** · CI/CD, tracing, caching, access control, monitoring and rollback | Deploy the service, load-test it and investigate slow requests. |
| **14** | **Agentic AI** · Workflows, tool calling, memory, permissions and recovery | Build an assistant with clear tool limits and approval steps. |
| **15** | **Capstone development** · Requirements, Arabic data, retrieval, generation and evaluation | Release a beta of an Arabic customer review analysis system with evidence for its findings. |
| **16** | **System design and portfolio** · Failure analysis, cost, latency and architecture decisions | Document the trade-offs, publish a demo and present the results. |

## How I study

My plan leaves **six days each week for study and one for rest or review**. I start with a question, build the smallest example I can check, then change one thing and measure the effect. I keep the notebooks, code, tests and results together so I can revisit the decisions behind each implementation.

[Browse language modeling](01-language-modeling) · [Browse Transformer components](02-transformer)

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
  <a href="#the-roadmap">Back to the roadmap</a>
</p>
