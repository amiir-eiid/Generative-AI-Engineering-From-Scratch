import torch
from torch import nn

from .training_config import TrainingConfig


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:

    decay_params = []
    no_decay_params = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.ndim >= 2:
            decay_params.append(parameter)

        else:
            no_decay_params.append(parameter)

    if not decay_params and not no_decay_params:
        raise ValueError("Model has no trainable parameters")

    param_groups = []

    if decay_params:

        param_groups.append({"params": decay_params, "weight_decay": config.weight_decay})

    if no_decay_params:

        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.max_lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps
    )

    return optimizer