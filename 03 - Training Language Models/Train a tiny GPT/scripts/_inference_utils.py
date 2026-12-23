"""Shared checkpoint loading for inference and evaluation."""
from pathlib import Path

import torch
from tokenizers import Tokenizer

from tiny_gpt import GPT, GPTConfig
from scripts.train import file_sha256


def load_model(checkpoint_path, tokenizer_path, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Expected a Tiny GPT format-version-1 checkpoint")
    config = GPTConfig(**checkpoint["model_config"])
    tokenizer_path = Path(tokenizer_path)
    if checkpoint["data_signature"]["tokenizer_sha256"] != file_sha256(tokenizer_path):
        raise ValueError("Tokenizer does not match the checkpoint")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model")
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, tokenizer, device
