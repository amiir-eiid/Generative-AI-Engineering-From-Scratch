"""Command-line entry point for the Day 17 Tiny GPT trainer."""
import argparse
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tiny_gpt import GPT, GPTConfig
from tiny_gpt.lm_data import LanguageModelDataset
from tiny_gpt.training_config import TrainingConfig
from tiny_gpt.optimizer import build_optimizer
from tiny_gpt.scheduler import LearningRateSchedule, calculate_training_steps
from tiny_gpt.trainer import Trainer
from tiny_gpt.checkpoint import save_checkpoint, load_checkpoint


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/day16_sample/train.bin"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/day16_sample/tokenizer.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--stop-after", type=int, default=None,
                        help="Stop at this absolute completed epoch; keep the original LR plan")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or args.log_every < 1:
        parser.error("CPU threads and log interval must be positive")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        parser.error("--stop-after must be between 1 and --epochs")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.resume and not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.resume and args.checkpoint.exists():
        raise FileExistsError(f"Checkpoint exists: {args.checkpoint}. Use --resume or a new path.")

    config = TrainingConfig(epochs=args.epochs, micro_batch_size=args.micro_batch_size,
                            accumulation_steps=args.accumulation_steps)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(config.seed)

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tokenizer.get_vocab_size()
    if not 1 <= vocab_size <= 65536:
        raise ValueError("Expected vocabulary compatible with uint16 data")
    model_config = GPTConfig(vocab_size=vocab_size)
    dataset = LanguageModelDataset(args.data, model_config.context_size)
    if int(dataset.tokens.max()) >= vocab_size:
        raise ValueError("Token ID outside tokenizer vocabulary")
    data_signature = {
        "data_sha256": file_sha256(args.data),
        "tokenizer_sha256": file_sha256(args.tokenizer),
    }

    loader_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(dataset, batch_size=config.micro_batch_size,
                              shuffle=True, generator=loader_generator,
                              num_workers=0, drop_last=False)
    model = GPT(model_config).to(device)
    optimizer = build_optimizer(model, config)
    total_steps = calculate_training_steps(len(train_loader), config)
    schedule = LearningRateSchedule(config, total_steps)
    trainer = Trainer(model, optimizer, schedule, config, device)

    if args.resume:
        load_checkpoint(args.checkpoint, trainer, loader_generator, data_signature)
    print(f"Device: {device} | vocab: {vocab_size} | examples: {len(dataset)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}"
          f" | planned updates: {total_steps}")
    print(f"Effective batch size: {config.effective_batch_size} (full windows)")
    stop_epoch = args.stop_after if args.stop_after is not None else config.epochs
    for _ in range(trainer.completed_epochs, stop_epoch):
        metrics = trainer.train_epoch(train_loader, log_every=args.log_every)
        save_checkpoint(args.checkpoint, trainer, loader_generator, data_signature)
        print(f"Epoch {metrics['epoch']}/{config.epochs} | loss={metrics['loss']:.4f}"
              f" | tokens={metrics['tokens']:,} | updates={metrics['updates']}")
        print(f"Saved: {args.checkpoint}")
    print(f"Completed epochs: {trainer.completed_epochs}; updates: {trainer.global_step}")
    return trainer


if __name__ == "__main__":
    main()
