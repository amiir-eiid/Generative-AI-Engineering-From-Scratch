import math
import torch
import torch.nn.functional as F


@torch.inference_mode()
def evaluate_perplexity(model, dataloader, device):

    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0

    try:
        for inputs, targets in dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)

            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum"
            )

            total_nll += nll.item()

            total_tokens += (targets != -100).sum().item()

        if total_tokens == 0:
            raise ValueError("No valid evaluation tokens")

        mean_nll = total_nll / total_tokens

        perplexity = math.exp(mean_nll)

        return {
            "loss": mean_nll,
            "perplexity": perplexity,
            "num_tokens": total_tokens
        }

    finally:
        model.train(was_training)