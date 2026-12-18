# Text Generation Pipeline responsible for managing the text generation process. It handles the input prompt, generates the output text, and manages the decoding process.

# import necessary libraries
import torch
import math


import math
import torch


def select_next_token(logits,*, temperature=1.0, top_k=None, top_p=1.0, do_sample=True, generator=None):  # * mean any parameter after this must be have the same name 

    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError("Expected floating-point [B,V] scores")

    if ( not math.isfinite(temperature)or temperature < 0 or not 0 < top_p <= 1):
        raise ValueError("Invalid sampling parameters")

    if top_k is not None and ( type(top_k) is not int or not 1 <= top_k <= logits.size(1)):
        raise ValueError("Invalid top_k")

    scores = logits.float()

    if not torch.isfinite(scores.max(dim=-1).values).all():  # Check the Logit Numerical Stability
        raise ValueError("Invalid logits")

    if not do_sample or temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)   # Gready Decoding 

    # Top-k
    ids = None

    if top_k is not None:
        scores, ids = scores.topk(top_k, dim=-1)

    scores = ( scores - scores.amax(dim=-1, keepdim=True) ) / temperature  # Numerical Stability 

    # Top-P
    if top_p < 1:

        scores, order = scores.sort(descending=True, dim=-1)  # Order it

        ids = order if ids is None else ids.gather(1, order)

        total = scores.softmax(-1).cumsum(-1)  # Mask

        remove = torch.zeros_like(total,dtype=torch.bool)

        remove[:, 1:] = total[:, :-1] >= top_p

        scores = scores.masked_fill(remove, -torch.inf)

    probs = scores.softmax(-1)

    if not torch.isfinite(probs).all():
        raise ValueError("Invalid probabilities")

    local = torch.multinomial(probs, 1, generator=generator)  # Chose the token 

    return local if ids is None else ids.gather(1, local)  # Return the orginal Index




# Generation Loop
@torch.inference_mode()
def generate(model, input_ids, *, context_size, max_new_tokens=32, eos_id=None, pad_id=0, seed=None, **sampling):

    if ( input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype != torch.long):
        raise ValueError("Invalid input IDs")

    if type(context_size) is not int or context_size < 1:
        raise ValueError("Invalid context size")

    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("Invalid max_new_tokens")

    batch, width = input_ids.shape

    device = input_ids.device

    rng = (None if seed is None else torch.Generator(device=device).manual_seed(seed))

    output = input_ids

    lengths = torch.full((batch,), width, device=device, dtype=torch.long)

    finished = torch.zeros(batch, device=device, dtype=torch.bool)

    training = model.training

    model.eval()

    try:

        for _ in range(max_new_tokens):

            active = ~finished

            context = output[active, -context_size:]

            logits = model(context)

            if logits.ndim != 3 or logits.shape[:2] != context.shape:
                raise ValueError("Invalid model output shape")

            for special in (pad_id, eos_id):

                if special is not None and not 0 <= special < logits.size(-1):
                    raise ValueError("Invalid special token ID")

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