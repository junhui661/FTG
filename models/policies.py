import torch
import torch.nn.functional as F
from models.ftg import token_commits

_orig_sdpa = F.scaled_dot_product_attention


class CAP:
    on = False
    A = None
    BLOCK = None


def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    out = _orig_sdpa(
        q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw
    )
    if CAP.on:
        H = q.shape[1]
        kk = k if k.shape[1] == H else k.repeat_interleave(H // k.shape[1], dim=1)
        s = (q[0].float() @ kk[0].float().transpose(-1, -2)) * (
            scale if scale is not None else q.shape[-1] ** -0.5
        )
        if attn_mask is not None:
            am = attn_mask[0] if attn_mask.dim() == 4 else attn_mask
            s = s.masked_fill(~am, float("-inf")) if am.dtype == torch.bool else s + am.float()
        CAP.A = s.softmax(-1).mean(0)
    return out


def _last_layer(model):
    for path in ("encoder.layers", "model.transformer.blocks", "model.layers"):
        o = model
        try:
            for p in path.split("."):
                o = getattr(o, p)
            return o[-1]
        except AttributeError:
            continue
    raise AttributeError("last layer not found")


def install(model):
    F.scaled_dot_product_attention = _sdpa
    torch.nn.functional.scaled_dot_product_attention = _sdpa
    ll = _last_layer(model)
    ll.register_forward_pre_hook(lambda *a: setattr(CAP, "on", True))
    ll.register_forward_hook(lambda *a: setattr(CAP, "on", False))


def block_attn(L):
    A = CAP.A
    if A.shape[0] == L:
        return A[:, -L:]
    a, b = CAP.BLOCK
    return A[a:b, a:b]


def _greedy(conf, ent, masked, A, alpha, stop):
    """stop(selected_list, cand) -> True to stop before adding cand (never before the first)."""
    sel = torch.zeros_like(masked)
    scores = torch.where(masked, conf, torch.full_like(conf, float("-inf")))
    chosen = []
    while True:
        j = int(torch.argmax(scores))
        if not torch.isfinite(scores[j]):
            break
        if chosen and stop(chosen, j):
            break
        chosen.append(j)
        sel[j] = True
        scores[j] = float("-inf")
        scores = scores - alpha * A[:, j].float() * (1.0 - float(conf[j]))
        scores[sel | ~masked] = float("-inf")
    return sel


def _eb_stop(gamma, ent):
    def stop(ch, j):
        e = [float(ent[i]) for i in ch] + [float(ent[j])]
        return sum(e) - max(e) > gamma

    return stop


def attention_bound(gamma, alpha=40.0):
    alpha = 40.0 if alpha is None else alpha

    def f(conf, ent, masked, x0=None):
        A = block_attn(conf.shape[0])
        return _greedy(conf, ent, masked, A, alpha, _eb_stop(gamma, ent))

    return f


def entropy_bound(gamma):
    """Vanilla EB-Sampler as in the ADAS code: confidence order, stop when sum(H) - max(H) > gamma."""

    def f(conf, ent, masked, x0=None):
        A = torch.zeros(conf.shape[0], conf.shape[0], device=conf.device)
        return _greedy(conf, ent, masked, A, 0.0, _eb_stop(gamma, ent))

    return f


FB = dict(passes=0, fallback=0, fallback_fragile=0)


def fragile_gate(
    base, tau_strict=0.8, empty="argmax", tau_dup=None, *, review_gain=None, max_deferrals=None
):

    from models import tokens as decode

    def f(conf, ent, masked, x0=None, cur=None):
        sel = base(conf, ent, masked, x0)
        base_sel = sel
        eff = torch.where(masked, x0, cur) if cur is not None else x0
        dup = torch.zeros_like(masked)
        dup[1:] |= eff[1:] == eff[:-1]
        dup[:-1] |= eff[:-1] == eff[1:]
        frag = decode.NUM_MASK[x0] | dup
        gain = review_gain(conf, ent, masked, x0, cur) if review_gain is not None else None
        sel = token_commits(
            sel,
            conf,
            decode.NUM_MASK[x0],
            dup,
            tau_strict,
            tau_dup,
            review_gain=gain,
            max_deferrals=max_deferrals,
        )
        FB["passes"] += 1
        if not sel.any():
            if empty == "base":
                return base_sel
            c = torch.where(masked, conf, torch.full_like(conf, -1.0))
            j = torch.argmax(c)
            sel[j] = True
            FB["fallback"] += 1
            FB["fallback_fragile"] += int(bool(frag[j]))
        return sel

    for k in ("observe", "reset"):
        if hasattr(base, k):
            setattr(f, k, getattr(base, k))
    return f


_RNG = None


def control_gate(base, tau_strict, mode):

    from models import tokens as decode

    def f(conf, ent, masked, x0=None, cur=None):
        global _RNG
        sel = base(conf, ent, masked, x0)
        eff = torch.where(masked, x0, cur) if cur is not None else x0
        dup = torch.zeros_like(masked)
        dup[1:] |= eff[1:] == eff[:-1]
        dup[:-1] |= eff[:-1] == eff[1:]
        num = decode.NUM_MASK[x0]
        low = conf < tau_strict
        if mode == "num":
            drop = sel & num & low
        elif mode == "dupo":
            drop = sel & dup & low
        elif mode == "all":
            drop = sel & low
        else:
            k = int((sel & (num | dup) & low).sum())
            drop = torch.zeros_like(sel)
            idx = torch.nonzero(sel).flatten()
            if k > 0:
                if mode == "rand":
                    if _RNG is None:
                        _RNG = torch.Generator().manual_seed(0)
                    pick = idx[torch.randperm(len(idx), generator=_RNG)[:k].to(idx.device)]
                elif mode == "low":
                    pick = idx[torch.argsort(conf[idx])[:k]]
                else:
                    raise ValueError(mode)
                drop[pick] = True
        sel = sel & ~drop
        if not sel.any():
            c = torch.where(masked, conf, torch.full_like(conf, -1.0))
            sel[torch.argmax(c)] = True
        return sel

    return f


def ftg(gamma, tau_strict=0.8):
    return fragile_gate(entropy_bound(gamma), 0.8 if tau_strict is None else tau_strict)


def fixed_count(k):
    k = int(k)

    def f(conf, ent, masked, x0=None):
        n = int(masked.sum())
        c = torch.where(masked, conf, torch.full_like(conf, -1.0))
        sel = torch.zeros_like(masked)
        sel[torch.topk(c, min(n, k)).indices] = True
        return sel

    return f


def confidence_threshold(tau):
    def f(conf, ent, masked, x0=None):
        c = torch.where(masked, conf, torch.full_like(conf, -1.0))
        sel = (c >= tau) & masked
        sel[torch.argmax(c)] = True
        return sel

    return f
