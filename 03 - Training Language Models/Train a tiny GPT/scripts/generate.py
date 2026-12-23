"""Generate text using a trained Tiny GPT checkpoint and its tokenizer."""
import argparse
from pathlib import Path

import torch
from tiny_gpt import generate
from scripts._inference_utils import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("data/day16_sample/tokenizer.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer, args.device)
    ids = tokenizer.encode(args.prompt).ids
    if not ids:
        parser.error("Prompt must encode to at least one token")
    pad_id = tokenizer.token_to_id("<PAD>")
    output, lengths = generate(
        model, torch.tensor([ids], dtype=torch.long, device=device),
        context_size=model.config.context_size, max_new_tokens=args.max_new_tokens,
        eos_id=tokenizer.token_to_id("<EOS>"), pad_id=0 if pad_id is None else pad_id,
        last_token_only=True, temperature=args.temperature, top_k=args.top_k,
        top_p=args.top_p, seed=args.seed,
    )
    generated = tokenizer.decode(output[0, :int(lengths[0].item())].tolist(),
                                 skip_special_tokens=True)
    print(generated)
    return generated


if __name__ == "__main__":
    main()
