import torch, math
from tiny_gpt import GPT, GPTConfig
from tiny_gpt import generate

torch.manual_seed(42)
m = GPT(GPTConfig()).eval()
x = torch.randint(8192, (2, 10))
with torch.inference_mode():
    scores = m(x)[:, -1]
    p = scores.softmax(-1)
    print("PyTorch", torch.__version__)
    print("Logits std", scores.std().item())
    print(
        "Entropy (bits)", (-(p * scores.log_softmax(-1)).sum(-1) / math.log(2)).tolist()
    )
    print("Maximum probability", p.amax(-1).tolist())
    print("Last input", x[:, -1].tolist())
    for sample in [False, True]:
        ids, lengths = generate(
            m,
            x,
            context_size=256,
            max_new_tokens=5,
            do_sample=sample,
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            last_token_only=True,
            seed=42,
        )
        print("Sampling", sample, ids[:, 10:].tolist())
