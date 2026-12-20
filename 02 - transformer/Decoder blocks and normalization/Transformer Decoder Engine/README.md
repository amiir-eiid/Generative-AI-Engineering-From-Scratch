# Transformer Decoder Engine
A small PyTorch decoder stack with pre-RMSNorm, rotary causal attention and selectable SwiGLU or GELU feed-forward layers. The input is floating-point hidden states (B,T,D). The output has the same shape. No vocabulary head, training data or pretrained weights are included.

## Reading guide
1. demo.py changes the final four inputs and checks how the prefix responds.
2. model.py defines Config, RMSNorm, SwiGLU, DecoderBlock and DecoderStack. GELU uses 4 times the model width. The hidden setting controls SwiGLU only.
3. attention_engine/torch_engine.py comes from amir-4/generative-ai-from-scratch under 02-transformer/Self-attention and causal mask/Attention Engine From Scratch. The implementation uses fused QKV and supports manual or sdpa attention.
4. test_decoder.py covers seven checks. True in valid_tokens means a real token. Mask padding in the loss separately when training.

## CPU reference run
Python 3.12, PyTorch 2.16 CPU, float32, seed 11, batch 2, length 10, width 128, four heads and four blocks. All seven tests passed.

| FFN | Width | Parameters | Weight MiB | Max prefix change | Max suffix change |
|---|---:|---:|---:|---:|---:|
| GELU | 512 | 787584 | 3.004 | 0 | 4.67258 |
| SwiGLU | 352 | 803968 | 3.067 | 0 | 4.82412 |

These are untrained networks. Suffix changes can vary across platforms. Memory counts parameters only. No speed or language-quality claim follows from this comparison.
