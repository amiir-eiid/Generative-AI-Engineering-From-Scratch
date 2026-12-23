import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:

    # Training settings
    epochs: int = 5
    micro_batch_size: int = 2
    accumulation_steps: int = 4

    # Learning rate
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_ratio: float = 0.1

    # AdamW settings
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1

    # Stability
    max_grad_norm: float = 1.0

    # Reproducibility
    seed: int = 42

    # Mixed Precision settings
    precision: str = "fp32"

    def __post_init__(self):

        integer_settings = (self.epochs, self.micro_batch_size, self.accumulation_steps)

        for value in integer_settings:

            if type(value) is not int or value < 1:
                raise ValueError("Training counts must be positive integers")

        float_settings = (
            self.max_lr,
            self.min_lr,
            self.warmup_ratio,
            self.beta1,
            self.beta2,
            self.eps,
            self.weight_decay,
            self.max_grad_norm
        )

        if not all(
            math.isfinite(value)
            for value in float_settings
        ):
            raise ValueError(
                "Training settings must be finite"
            )

        if not 0 <= self.min_lr <= self.max_lr:
            raise ValueError("Invalid learning rates")

        if self.max_lr <= 0:
            raise ValueError("max_lr must be positive")

        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid warmup_ratio")

        if not (
            0 <= self.beta1 < 1
            and 0 <= self.beta2 < 1
        ):
            raise ValueError("Invalid AdamW betas")

        if self.eps <= 0:
            raise ValueError("eps must be positive")

        if self.weight_decay < 0:
            raise ValueError("Invalid weight_decay")

        if self.max_grad_norm <= 0:
            raise ValueError("Invalid max_grad_norm")

        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")

        if self.precision not in ("fp32", "bf16"):

            raise ValueError("precision must be fp32 or bf16")

    @property
    def effective_batch_size(self):

        return (self.micro_batch_size * self.accumulation_steps)