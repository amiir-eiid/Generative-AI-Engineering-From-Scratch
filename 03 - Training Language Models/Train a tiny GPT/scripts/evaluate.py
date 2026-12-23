"""Evaluate a saved checkpoint on held-out token IDs."""
import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from tiny_gpt.evaluation import evaluate
from tiny_gpt.lm_data import LanguageModelDataset
from scripts._inference_utils import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/day16_sample/val.bin"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/day16_sample/tokenizer.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer, args.device)
    dataset = LanguageModelDataset(args.data, model.config.context_size)
    if int(dataset.tokens.max()) >= tokenizer.get_vocab_size():
        raise ValueError("Token ID outside tokenizer vocabulary")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, drop_last=False)
    metrics = evaluate(model, loader, device)
    print(f"Validation loss: {metrics['loss']:.6f}")
    print(f"Perplexity: {metrics['perplexity']:.6f}")
    print(f"Evaluated target tokens: {metrics['tokens']:,}")
    return metrics


if __name__ == "__main__":
    main()
