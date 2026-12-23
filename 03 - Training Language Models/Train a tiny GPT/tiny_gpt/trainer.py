
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .training_config import TrainingConfig
from .scheduler import LearningRateSchedule


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        schedule: LearningRateSchedule,
        config: TrainingConfig,
        device: torch.device
    ):
        self.model = model
        self.optimizer = optimizer
        self.schedule = schedule
        self.config = config
        self.device = torch.device(device)

        self.use_amp = (self.config.precision == "bf16")

        if self.use_amp:
            if self.device.type != "cuda":
                raise RuntimeError(
                    "BF16 training requires CUDA "
                    "in this project"
                )

            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("GPU does not support BF16")

        self.global_step = 0
        self.completed_epochs = 0

    def _forward_backward(self, x, y):
        if x.ndim != 2 or x.shape != y.shape:
            raise ValueError("Expected matching [B, T] inputs and targets")

        if x.dtype != torch.long or y.dtype != torch.long:
            raise TypeError("Inputs and targets must be torch.long")

        valid_tokens = int((y != -100).sum().item())

        if valid_tokens == 0:
            return 0.0, 0

        x = x.to(self.device)
        y = y.to(self.device)

        # Mixed Precision Forward Pass
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_amp
        ):
            logits = self.model(x)

        # Validate output shape
        if logits.ndim != 3 or logits.shape[:2] != y.shape:
            raise ValueError("Invalid model output shape")

        # FP32 Loss Calculation
        loss_sum = F.cross_entropy(
            logits.flatten(0, 1).float(),
            y.flatten(),
            ignore_index=-100,
            reduction="sum"
        )

        loss_value = loss_sum.item()

        if not math.isfinite(loss_value):
            raise FloatingPointError(
                "Non-finite training loss"
            )

        # Backward Pass
        loss_sum.backward()

        return loss_value, valid_tokens

    def _optimizer_step(
        self,
        tokens_in_window: int
    ):
        if tokens_in_window <= 0:
            raise ValueError(
                "Optimizer update requires valid tokens"
            )

        # Normalize accumulated gradients
        with torch.no_grad():
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(
                        tokens_in_window
                    )

        # Gradient clipping
        grad_norm = nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.config.max_grad_norm,
            norm_type=2.0,
            error_if_nonfinite=True
        )

        # Learning rate scheduling
        learning_rate = self.schedule.get_lr(
            self.global_step + 1
        )

        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        # Update parameters
        self.optimizer.step()

        self.global_step += 1

        self.optimizer.zero_grad(
            set_to_none=True
        )

        return learning_rate, grad_norm.item()

    def train_epoch(
        self,
        train_loader: DataLoader,
        log_every: int = 10
    ):
        if log_every < 1:
            raise ValueError(
                "log_every must be positive"
            )

        num_batches = len(train_loader)

        if num_batches == 0:
            raise ValueError(
                "Training DataLoader is empty"
            )

        self.model.train()

        self.optimizer.zero_grad(
            set_to_none=True
        )

        window_loss_sum = 0.0
        window_tokens = 0

        epoch_loss_sum = 0.0
        epoch_tokens = 0
        epoch_updates = 0

        for batch_idx, (x, y) in enumerate(
            train_loader,
            start=1
        ):
            # Process a micro batch
            loss_value, valid_tokens = (
                self._forward_backward(x, y)
            )

            # Collect statistics
            window_loss_sum += loss_value
            window_tokens += valid_tokens

            epoch_loss_sum += loss_value
            epoch_tokens += valid_tokens

            # Determine accumulation boundary
            should_update = (
                batch_idx % self.config.accumulation_steps == 0
                or batch_idx == num_batches
            )

            if not should_update:
                continue

            if window_tokens > 0:
                # Perform optimizer update
                learning_rate, grad_norm = (
                    self._optimizer_step(window_tokens)
                )

                epoch_updates += 1

                mean_loss = (
                    window_loss_sum / window_tokens
                )

                # Training logs
                if (
                    self.global_step == 1
                    or self.global_step % log_every == 0
                    or batch_idx == num_batches
                ):
                    print(
                        f"Step {self.global_step} | "
                        f"Loss: {mean_loss:.4f} | "
                        f"LR: {learning_rate:.6e} | "
                        f"Grad Norm: {grad_norm:.4f}"
                    )

            # Reset accumulation window
            window_loss_sum = 0.0
            window_tokens = 0

        if epoch_tokens == 0:
            raise ValueError(
                "Epoch contains no valid target tokens"
            )

        self.completed_epochs += 1

        return {
            "epoch": self.completed_epochs,
            "loss": epoch_loss_sum / epoch_tokens,
            "tokens": epoch_tokens,
            "updates": epoch_updates,
            "global_step": self.global_step
        }
