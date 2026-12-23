"""Epoch-boundary checkpoints for a single-device FP32 Trainer."""
import os
import tempfile
from pathlib import Path
from dataclasses import asdict
import torch
from .trainer import Trainer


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
                    loader_generator: torch.Generator, data_signature: dict) -> None:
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
                    loader_generator: torch.Generator, data_signature: dict) -> None:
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

    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    trainer.global_step = step
    trainer.completed_epochs = epoch
    trainer.optimizer.zero_grad(set_to_none=True)
    restore_rng_state(checkpoint["rng_state"], device, loader_generator)
    trainer.model.train()
