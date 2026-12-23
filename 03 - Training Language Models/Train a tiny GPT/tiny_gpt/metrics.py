"""Lightweight epoch metrics and atomic CSV export (standard library only)."""
import csv
import math
import os
import tempfile
from pathlib import Path

FIELDS = (
    "epoch", "precision", "train_loss", "val_loss", "val_perplexity",
    "train_tokens", "val_tokens", "updates", "global_step",
    "training_seconds", "tokens_per_second", "peak_allocated_mib",
    "peak_reserved_mib", "is_best", "bad_epochs",
)


def validate_history(history: list, completed_epochs: int) -> None:
    if not isinstance(history, list) or len(history) != completed_epochs:
        raise ValueError("Metrics history length does not match completed epochs")
    best = math.inf
    previous_step = 0
    bad = 0
    precision = None
    for epoch, row in enumerate(history, 1):
        if not isinstance(row, dict) or set(row) != set(FIELDS):
            raise ValueError("Invalid metrics columns")
        if type(row["epoch"]) is not int or row["epoch"] != epoch:
            raise ValueError("Metrics epochs must be consecutive")
        if row["precision"] not in ("fp32", "bf16"):
            raise ValueError("Invalid precision")
        if precision is not None and row["precision"] != precision:
            raise ValueError("Mixed precision settings within one run")
        precision = row["precision"]
        for key in ("train_loss", "val_loss", "training_seconds", "tokens_per_second"):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"Invalid metric: {key}")
        if row["training_seconds"] <= 0 or row["tokens_per_second"] <= 0:
            raise ValueError("Training time and throughput must be positive")
        if math.isnan(row["val_perplexity"]) or row["val_perplexity"] < 1:
            raise ValueError("Invalid perplexity")
        for key in ("train_tokens", "val_tokens", "updates", "global_step"):
            if type(row[key]) is not int or row[key] < 1:
                raise ValueError(f"Invalid count: {key}")
        if row["global_step"] != previous_step + row["updates"]:
            raise ValueError("Inconsistent optimizer step counts")
        previous_step = row["global_step"]
        allocated, reserved = row["peak_allocated_mib"], row["peak_reserved_mib"]
        if (allocated is None) != (reserved is None):
            raise ValueError("Incomplete CUDA memory metrics")
        if allocated is not None and (
            not math.isfinite(allocated) or not math.isfinite(reserved)
            or not 0 <= allocated <= reserved
        ):
            raise ValueError("Invalid CUDA memory metrics")
        improved = row["val_loss"] < best
        if improved:
            best = row["val_loss"]
            bad = 0
        else:
            bad += 1
        if row["is_best"] is not improved or row["bad_epochs"] != bad:
            raise ValueError("Inconsistent model-selection metrics")


def write_metrics(path: str | Path, history: list) -> None:
    """Replace the CSV from checkpoint history, not append duplicate rows."""
    validate_history(history, len(history))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(history)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
