import math

from .training_config import TrainingConfig


def calculate_training_steps(batches_per_epoch: int, config: TrainingConfig) -> int:

    if batches_per_epoch < 1:
        raise ValueError("DataLoader must contain at least one batch")

    updates_per_epoch = math.ceil(batches_per_epoch / config.accumulation_steps)

    return updates_per_epoch * config.epochs


class LearningRateSchedule:

    def __init__(self, config: TrainingConfig, total_steps: int):

        if total_steps < 1:
            raise ValueError("total_steps must be positive")

        self.config = config
        self.total_steps = total_steps

        self.warmup_steps = min(
            int(total_steps * config.warmup_ratio), total_steps - 1)

    def get_lr(self, step: int) -> float:

        if step < 1:
            raise ValueError("step numbering starts from 1")

        max_lr = self.config.max_lr
        min_lr = self.config.min_lr

        # Single-update training
        if self.total_steps == 1:

            if step == 1:
                return max_lr

            return min_lr

        # Linear Warmup
        if step <= self.warmup_steps:

            return max_lr * (
                step / self.warmup_steps
            )

        # Final LR
        if step >= self.total_steps:

            return min_lr

        # Cosine Decay
        decay_start = max(self.warmup_steps,1)

        progress = ((step - decay_start) / (self.total_steps - decay_start))

        coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))

        return min_lr + coefficient * (max_lr - min_lr)