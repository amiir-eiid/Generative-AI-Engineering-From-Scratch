"""Day 20 Tiny GPT training entry point with mixed precision and validation."""

import argparse
import hashlib
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tiny_gpt import GPT, GPTConfig
from tiny_gpt.lm_data import LanguageModelDataset
from tiny_gpt.training_config import TrainingConfig
from tiny_gpt.optimizer import build_optimizer
from tiny_gpt.scheduler import LearningRateSchedule, calculate_training_steps
from tiny_gpt.trainer import Trainer
from tiny_gpt.checkpoint import (
    save_checkpoint, load_checkpoint, verify_best_checkpoint,
)
from tiny_gpt.early_stopping import EarlyStopping
from tiny_gpt.metrics import write_metrics
from tiny_gpt.evaluation import evaluate


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/day16_sample/train.bin"),
    )
    parser.add_argument(
        "--val-data",
        type=Path,
        default=Path("data/day16_sample/val.bin"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("data/day16_sample/tokenizer.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/latest.pt"),
    )
    parser.add_argument(
        "--best-checkpoint", type=Path, default=None,
        help="Defaults to best.pt next to latest.pt, or <checkpoint_stem>_best.pt",
    )
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="fp32",
    )
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Stop at this absolute completed epoch; keep the original LR plan",
    )

    args = parser.parse_args(argv)

    if args.patience < 1:
        parser.error("--patience must be positive")

    if args.cpu_threads < 1 or args.log_every < 1:
        parser.error("CPU threads and log interval must be positive")

    if args.stop_after is not None and not 1 <= args.stop_after <= args.epochs:
        parser.error("--stop-after must be between 1 and --epochs")

    return args


def main(argv=None):
    args = parse_args(argv)

    # Checkpoint safety: keep both files within the same experiment.
    best_path = args.best_checkpoint
    if best_path is None:
        if args.checkpoint.name == "latest.pt":
            best_path = args.checkpoint.with_name("best.pt")
        else:
            best_path = args.checkpoint.with_name(
                args.checkpoint.stem + "_best" + args.checkpoint.suffix
            )
    metrics_name = ("metrics.csv" if args.checkpoint.name == "latest.pt"
                    else args.checkpoint.stem + "_metrics.csv")
    metrics_path = args.checkpoint.with_name(metrics_name)
    outputs = (args.checkpoint, best_path, metrics_path)
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("Latest, best and metrics paths must be different")
    if {path.resolve() for path in outputs} & {
        path.resolve() for path in (args.data, args.val_data, args.tokenizer)
    }:
        raise ValueError("Output paths must not overwrite input data")
    if args.resume:
        for path in (args.checkpoint, best_path):
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
    else:
        for path in outputs:
            if path.exists():
                raise FileExistsError(
                    f"Checkpoint exists: {path}. Use --resume or a new path."
                )
    early_stopping = EarlyStopping(patience=args.patience)
    history = []

    # Training configuration
    config = TrainingConfig(
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        accumulation_steps=args.accumulation_steps,
        precision=args.precision,
    )

    # Device setup
    device_name = args.device

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    device = torch.device(device_name)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(config.seed)

    # Load tokenizer
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tokenizer.get_vocab_size()

    if not 1 <= vocab_size <= 65536:
        raise ValueError("Expected vocabulary compatible with uint16 data")

    model_config = GPTConfig(vocab_size=vocab_size)

    # Training and validation datasets
    dataset = LanguageModelDataset(
        args.data,
        model_config.context_size,
    )

    if int(dataset.tokens.max()) >= vocab_size:
        raise ValueError("Token ID outside tokenizer vocabulary")

    val_dataset = LanguageModelDataset(
        args.val_data,
        model_config.context_size,
    )

    if int(val_dataset.tokens.max()) >= vocab_size:
        raise ValueError("Validation token ID outside vocabulary")

    # Data signatures for reproducible checkpoint resume
    data_signature = {
        "data_sha256": file_sha256(args.data),
        "tokenizer_sha256": file_sha256(args.tokenizer),
        "val_data_sha256": file_sha256(args.val_data),
    }

    # DataLoaders
    loader_generator = torch.Generator().manual_seed(config.seed)

    train_loader = DataLoader(
        dataset,
        batch_size=config.micro_batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.micro_batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    # Build model, optimizer, scheduler and trainer
    model = GPT(model_config).to(device)
    optimizer = build_optimizer(model, config)
    total_steps = calculate_training_steps(len(train_loader), config)
    schedule = LearningRateSchedule(config, total_steps)
    trainer = Trainer(model, optimizer, schedule, config, device)

    # Restore an existing compatible checkpoint
    if args.resume:
        load_checkpoint(
            args.checkpoint,
            trainer,
            loader_generator,
            data_signature,
            early_stopping=early_stopping,
            history=history,
        )
        verify_best_checkpoint(best_path, trainer, data_signature, early_stopping)

        # Rebuild CSV from the authoritative checkpoint if missing or stale.
        write_metrics(metrics_path, history)

        if early_stopping.should_stop:
            print("This run has already stopped early.")
            print(f"Best epoch: {early_stopping.best_epoch}")
            return trainer

    # Training information
    print(f"Device: {device} | vocab: {vocab_size}")
    print(f"Precision: {config.precision.upper()}")
    print(f"Early stopping patience: {early_stopping.patience}")
    print(f"Best checkpoint: {best_path}")
    print(f"Metrics CSV: {metrics_path}")
    print(f"Training examples: {len(dataset):,}")
    print(f"Validation examples: {len(val_dataset):,}")
    print(
        f"Parameters: {sum(p.numel() for p in model.parameters()):,}"
        f" | planned updates: {total_steps}"
    )
    print(
        f"Effective batch size: {config.effective_batch_size} "
        "(full windows)"
    )

    stop_epoch = (
        args.stop_after if args.stop_after is not None else config.epochs
    )

    # Training and validation loop
    for _ in range(trainer.completed_epochs, stop_epoch):
        print(f"\n--- Epoch {trainer.completed_epochs + 1}/{config.epochs} ---")

        # Measure training only
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        start_time = time.perf_counter()

        metrics = trainer.train_epoch(
            train_loader,
            log_every=args.log_every,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed_time = time.perf_counter() - start_time
        tokens_per_second = metrics["tokens"] / elapsed_time

        print(f"Training Loss: {metrics['loss']:.4f}")
        print(f"Training Tokens: {metrics['tokens']:,}")
        print(f"Optimizer Updates: {metrics['updates']:,}")
        print(f"Epoch Time: {elapsed_time:.2f} sec")
        print(f"Throughput: {tokens_per_second:,.2f} tokens/sec")

        peak_allocated = peak_reserved = None
        if device.type == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
            peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**2

            print(f"Peak Allocated VRAM: {peak_allocated:.2f} MiB")
            print(f"Peak Reserved VRAM: {peak_reserved:.2f} MiB")

        # Validation: FP32, no gradients, no optimizer updates
        print("\nRunning Validation...")

        val_metrics = evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
        )

        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Validation Perplexity: {val_metrics['perplexity']:.4f}")
        print(f"Validation Tokens: {val_metrics['tokens']:,}")

        # Model selection and stopping decision
        improved = early_stopping.step(
            val_metrics["loss"], trainer.completed_epochs
        )

        history.append({
            "epoch": trainer.completed_epochs,
            "precision": config.precision,
            "train_loss": metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_perplexity": val_metrics["perplexity"],
            "train_tokens": metrics["tokens"],
            "val_tokens": val_metrics["tokens"],
            "updates": metrics["updates"],
            "global_step": trainer.global_step,
            "training_seconds": elapsed_time,
            "tokens_per_second": tokens_per_second,
            "peak_allocated_mib": peak_allocated,
            "peak_reserved_mib": peak_reserved,
            "is_best": improved,
            "bad_epochs": early_stopping.bad_epochs,
        })

        if improved:
            save_checkpoint(
                best_path, trainer, loader_generator, data_signature,
                early_stopping=early_stopping, history=history,
            )
            print(f"New best checkpoint: {best_path}")

        # Save latest even on the epoch that triggers early stopping.
        save_checkpoint(
            args.checkpoint, trainer, loader_generator, data_signature,
            early_stopping=early_stopping, history=history,
        )
        write_metrics(metrics_path, history)

        print(f"Saved latest: {args.checkpoint}")
        print(f"Best epoch: {early_stopping.best_epoch}")
        print(f"Best validation loss: {early_stopping.best_val_loss:.4f}")
        print(
            f"Patience counter: {early_stopping.bad_epochs}/"
            f"{early_stopping.patience}"
        )

        if early_stopping.should_stop:
            print("Early stopping triggered.")
            break

    print(
        f"\nCompleted epochs: {trainer.completed_epochs}; "
        f"updates: {trainer.global_step}"
    )

    return trainer


if __name__ == "__main__":
    main()
