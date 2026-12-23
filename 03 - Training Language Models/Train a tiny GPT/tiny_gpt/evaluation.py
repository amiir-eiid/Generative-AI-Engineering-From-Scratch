"""Token-weighted next-token cross-entropy and perplexity."""
import math

import torch
from torch.nn import functional as F


@torch.inference_mode()
def evaluate(model, data_loader, device):
    training = model.training
    model.eval()
    loss_sum = 0.0
    token_count = 0
    try:
        for x, y in data_loader:
            if x.ndim != 2 or x.shape != y.shape:
                raise ValueError("Expected matching [B, T] inputs and targets")
            if x.dtype != torch.long or y.dtype != torch.long:
                raise TypeError("Inputs and targets must be torch.long")
            x, y = x.to(device), y.to(device)
            count = int(y.ne(-100).sum().item())
            if count == 0:
                continue
            logits = model(x)
            if logits.ndim != 3 or logits.shape[:2] != y.shape:
                raise ValueError("Invalid model output shape")
            batch_loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(),
                                         ignore_index=-100, reduction="sum").item()
            if not math.isfinite(batch_loss):
                raise FloatingPointError("Non-finite evaluation loss")
            loss_sum += batch_loss
            token_count += count
        if token_count == 0:
            raise ValueError("Evaluation contains no valid target tokens")
        mean_loss = loss_sum / token_count
        try:
            perplexity = math.exp(mean_loss)
        except OverflowError:
            perplexity = math.inf
        return {"loss": mean_loss, "perplexity": perplexity, "tokens": token_count}
    finally:
        model.train(training)
