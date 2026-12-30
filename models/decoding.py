import torch
import torch.nn.functional as F
from models import policies


@torch.no_grad()
def llada_generate(
    model, prompt_ids, gen_length, block_length, policy, mask_id, stop_ids, trace=False, shift=False
):
    """shift=True for Dream (AR-initialised): logits at position i-1 predict token i."""
    dev = prompt_ids.device
    P = prompt_ids.shape[1]
    x = torch.full((1, P + gen_length), mask_id, dtype=torch.long, device=dev)
    x[:, :P] = prompt_ids
    stop = torch.tensor(stop_ids, device=dev)
    nfe, steps = 0, []
    import inspect

    accepts_current = "cur" in inspect.signature(policy).parameters
    observe = getattr(policy, "observe", None)
    if observe is not None and hasattr(policy, "reset"):
        policy.reset(gen_length)
    if block_length <= 0 or gen_length <= 0 or gen_length % block_length:
        raise ValueError("Generation length must be a positive multiple of block length")
    for b in range(gen_length // block_length):
        s = slice(P + b * block_length, P + (b + 1) * block_length)

        while True:
            masked = x[0, s] == mask_id
            if not masked.any():
                break
            policies.CAP.BLOCK = (s.start, s.stop)
            lg = model(x).logits
            if shift:
                lg = torch.cat([lg[:, :1], lg[:, :-1]], 1)
            if observe is not None:
                observe(lg[0, P:], s.start - P, s.stop - P)
            logits = lg[0, s].float()
            nfe += 1
            probs = F.softmax(logits, -1)
            conf, x0 = probs.max(-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
            cur = x[0, s].clone()
            sel = (
                policy(conf, ent, masked, x0, cur=cur)
                if accepts_current
                else policy(conf, ent, masked, x0)
            )
            if not sel.any() or (sel & ~masked).any() or (x0[sel] == mask_id).any():
                raise RuntimeError(
                    "Invalid commit or predicted mask, stopping to prevent a stalled block"
                )
            cur[sel] = x0[sel]

            x[0, s] = cur
            if trace:
                p_ = torch.nonzero(sel).flatten()
                steps.append(
                    dict(
                        block=b,
                        pos=p_.tolist(),
                        tok=x0[p_].tolist(),
                        conf=conf[p_].tolist(),
                        n_masked_before=int(masked.sum()),
                    )
                )
        gen = x[0, P : P + (b + 1) * block_length]
        hit = torch.isin(gen, stop)
        if hit.any():
            first = int(torch.nonzero(hit)[0])
            return x[:, : P + first + 1], nfe, steps
    return x, nfe, steps
