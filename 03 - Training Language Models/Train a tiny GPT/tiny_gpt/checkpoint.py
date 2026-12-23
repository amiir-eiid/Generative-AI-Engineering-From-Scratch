"""Epoch-boundary checkpoints for a single-device Trainer (FP32 or BF16)."""
import os
import tempfile
from pathlib import Path
from dataclasses import asdict
import torch
from .trainer import Trainer
from .early_stopping import EarlyStopping
from .metrics import validate_history


def capture_rng_state(device: torch.device, loader_generator: torch.Generator) -> dict:
    state = {"cpu": torch.get_rng_state(),
             "loader": loader_generator.get_state(), "cuda": None}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict, device: torch.device,
                      loader_generator: torch.Generator) -> None:
    torch.set_rng_state(state["cpu"])
    loader_generator.set_state(state["loader"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device=device)


def save_checkpoint(path: str | Path, trainer: Trainer,
                    loader_generator: torch.Generator, data_signature: dict,
                    *, early_stopping: EarlyStopping | None = None,
                    history: list | None = None) -> None:
    # This format does not save partially accumulated gradients.
    if any(p.grad is not None for p in trainer.model.parameters()):
        raise ValueError("Save only after gradients have been cleared")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(trainer.device)
    checkpoint = {
        "format_version": 1,
        "model_config": asdict(trainer.model.config),
        "training_config": asdict(trainer.config),
        "model_state_dict": trainer.model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "global_step": trainer.global_step,
        "completed_epochs": trainer.completed_epochs,
        "total_steps": trainer.schedule.total_steps,
        "device_type": device.type,
        "data_signature": data_signature,
        "rng_state": capture_rng_state(device, loader_generator),
    }
    if early_stopping is not None:
        if early_stopping.last_epoch != trainer.completed_epochs:
            raise ValueError("Early stopping state does not match completed epoch")
        checkpoint["early_stopping"] = early_stopping.state_dict()
    if history is not None:
        validate_history(history, trainer.completed_epochs)
        checkpoint["metrics_history"] = history
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp",
                                         delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, trainer: Trainer,
                    loader_generator: torch.Generator, data_signature: dict,
                    *, early_stopping: EarlyStopping | None = None,
                    history: list | None = None) -> None:
    device = torch.device(trainer.device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checks = {
        "format_version": 1,
        "model_config": asdict(trainer.model.config),
        "training_config": asdict(trainer.config),
        "total_steps": trainer.schedule.total_steps,
        "data_signature": data_signature,
        "device_type": device.type,
    }
    for key, expected in checks.items():
        if checkpoint[key] != expected:
            raise ValueError(f"Checkpoint mismatch: {key}")
    step, epoch = checkpoint["global_step"], checkpoint["completed_epochs"]
    if (type(step) is not int or not 0 <= step <= trainer.schedule.total_steps
            or type(epoch) is not int or not 0 <= epoch <= trainer.config.epochs):
        raise ValueError("Invalid checkpoint progress")

    if early_stopping is not None:
        if "early_stopping" not in checkpoint:
            raise ValueError("Checkpoint lacks early stopping state; start a new run")
        if checkpoint["early_stopping"]["last_epoch"] != epoch:
            raise ValueError("Early stopping state does not match completed epoch")
        early_stopping.load_state_dict(checkpoint["early_stopping"])

    if history is not None:
        if "metrics_history" not in checkpoint:
            raise ValueError("Checkpoint lacks metrics history; start a new run")
        saved_history = checkpoint["metrics_history"]
        validate_history(saved_history, epoch)
        if saved_history and saved_history[-1]["global_step"] != step:
            raise ValueError("Metrics history does not match optimizer progress")
        history[:] = saved_history

    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    trainer.global_step = step
    trainer.completed_epochs = epoch
    trainer.optimizer.zero_grad(set_to_none=True)
    restore_rng_state(checkpoint["rng_state"], device, loader_generator)
    trainer.model.train()



def verify_best_checkpoint(path: str | Path, trainer: Trainer,
                           data_signature: dict,
                           early_stopping: EarlyStopping) -> None:
    """Refuse to resume if the separately saved best checkpoint is inconsistent."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "format_version": 1,
        "model_config": asdict(trainer.model.config),
        "training_config": asdict(trainer.config),
        "data_signature": data_signature,
        "device_type": torch.device(trainer.device).type,
        "total_steps": trainer.schedule.total_steps,
        "completed_epochs": early_stopping.best_epoch,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Best checkpoint mismatch: {key}")
    best_state = EarlyStopping(early_stopping.patience)
    best_state.load_state_dict(checkpoint["early_stopping"])
    if (best_state.best_epoch != early_stopping.best_epoch
            or best_state.last_epoch != early_stopping.best_epoch
            or best_state.best_val_loss != early_stopping.best_val_loss
            or best_state.bad_epochs != 0):
        raise ValueError("Best checkpoint does not match latest early stopping state")
