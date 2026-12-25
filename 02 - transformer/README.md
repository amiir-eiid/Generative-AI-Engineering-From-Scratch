# Building a decoder-only Transformer

Follow the data through the folders in this order.

| Stage | What to inspect |
| --- | --- |
| ByteBPE | How frequent byte pairs become reusable token IDs |
| Embeddings and positional encoding | How IDs become vectors and how RoPE rotates queries and keys |
| Self-attention | How each token combines values from allowed positions |
| Decoder blocks | How normalization, residual connections and feed-forward layers update those vectors |
| Logits and decoding | How a vocabulary projection and a sampling rule produce a token |
| Tiny GPT | How the components work together in a full model |

For batch size B and sequence length T, start with IDs shaped `[B,T]`. Embeddings add a hidden dimension D. Decoder blocks preserve `[B,T,D]`. The language modeling head returns `[B,T,V]` for vocabulary size V. Generation uses the last position to choose the next ID.

A useful debugging check is to change a future token in evaluation mode. Earlier logits should remain unchanged. The attention project tests this causal property.

[Repository overview](../)

## Explore

- [ByteBPE-Building-a-Tokenizer-from-Scratch](ByteBPE-Building-a-Tokenizer-from-Scratch/)
- [Decoder blocks and normalization](Decoder%20blocks%20and%20normalization/)
- [Embeddings & positional_encoding](Embeddings%20%26%20positional_encoding/)
- [Logits, Stoftmax & Decoding](Logits%2C%20Stoftmax%20%26%20Decoding/)
- [Self-attention and causal mask](Self-attention%20and%20causal%20mask/)
- [Tiny-GPT Language Model](Tiny-GPT%20Language%20Model/)
