import torch

NUM_MASK = None


def set_num_mask(tok, vocab_size=None, device="cuda"):
    import re

    global NUM_MASK
    V = len(tok)
    n = max(V, vocab_size or 0)
    NUM_MASK = torch.tensor(
        [bool(re.fullmatch(r"\s*\d+", tok.decode([i]))) for i in range(V)] + [False] * (n - V),
        device=device,
    )
    return NUM_MASK
