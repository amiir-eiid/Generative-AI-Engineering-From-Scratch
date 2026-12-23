"""Day 12 | PyTorch decoding for equal-length, unpadded prompts."""

import math
import torch


def select_next_token(
    logits, *, temperature=1.0, top_k=None, top_p=1.0, do_sample=True, generator=None
):
    """Convert [batch, vocabulary] scores into [batch, 1] original IDs."""
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("Expected floating-point [B,V] scores")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Use finite temperature >= 0 and 0 < top_p <= 1")
    if top_k is not None and (
        type(top_k) is not int or not 1 <= top_k <= logits.size(1)
    ):
        raise ValueError("top_k must be an integer in [1,V]")
    scores = logits.float()
    if not torch.isfinite(scores.max(dim=-1).values).all():
        raise ValueError("Each row needs a finite maximum and no NaN")
    if not do_sample or temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)

    ids = None
    if top_k is not None:
        scores, ids = scores.topk(top_k, dim=-1)
    # Subtract the maximum before scaling to avoid positive overflow.
    scores = (scores - scores.amax(dim=-1, keepdim=True)) / temperature
    if top_p < 1:
        scores, order = scores.sort(descending=True, dim=-1)
        ids = order if ids is None else ids.gather(1, order)
        total = scores.softmax(-1).cumsum(-1)
        remove = torch.zeros_like(total, dtype=torch.bool)
        remove[:, 1:] = total[:, :-1] >= top_p
        scores = scores.masked_fill(remove, -torch.inf)

    probs = scores.softmax(-1)
    if not torch.isfinite(probs).all():
        raise ValueError("Invalid probabilities. Check temperature and scores")
    local = torch.multinomial(probs, 1, generator=generator)
    return local if ids is None else ids.gather(1, local)


@torch.inference_mode()
def generate(
    model,
    input_ids,
    *,
    context_size,
    max_new_tokens=32,
    eos_id=None,
    pad_id=0,
    seed=None,
    last_token_only=False,
    **sampling
):
    """Return full IDs and true lengths including EOS. PAD fills finished rows.
    Model must accept [B,T] long IDs and return [B,T,V] logits on the same device.
    Sliding windows restart positions. No padded input or KV cache.
    """
    if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype != torch.long:
        raise ValueError("Expected nonempty torch.long [B,T] input")
    if type(context_size) is not int or context_size < 1:
        raise ValueError("context_size must be a positive integer")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    batch, width = input_ids.shape
    device = input_ids.device
    rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    output = input_ids
    lengths = torch.full((batch,), width, device=device, dtype=torch.long)
    finished = torch.zeros(batch, device=device, dtype=torch.bool)
    training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            active = ~finished
            context = output[active, -context_size:]
            logits = (
                model(context, last_token_only=True)
                if last_token_only
                else model(context)
            )
            expected = (context.size(0), 1) if last_token_only else context.shape
            if logits.ndim != 3 or logits.shape[:2] != expected:
                raise ValueError("Model must return [B,T,V] logits")
            for special in (pad_id, eos_id):
                if special is not None and not 0 <= special < logits.size(-1):
                    raise ValueError("Special ID outside vocabulary")
            chosen = select_next_token(logits[:, -1, :], generator=rng, **sampling)
            column = output.new_full((batch, 1), pad_id)
            column[active] = chosen
            output = torch.cat([output, column], dim=1)
            lengths[active] += 1
            if eos_id is not None:
                finished |= column[:, 0].eq(eos_id)
                if finished.all():
                    break
        return output, lengths
    finally:
        model.train(training)
