import json
import os

import torch
from models import policies as adas

ALPHA = 10.0
EPS = 1e-9
VOCAB = 262144
_REF = {}


def load_ref(path, device="cpu"):
    """Relative token frequencies as in load_baseline() of the public code."""
    key = (path, str(device))
    if key not in _REF:
        d = json.load(open(path, encoding="utf-8"))
        n = d["num_token"]
        cnt = d["p_baseline_dict"] if "p_baseline_dict" in d else d["token_frequency_dict"]
        t = torch.full((VOCAB,), 1.0 / n, dtype=torch.float32)
        ks = torch.tensor([int(k) for k in cnt], dtype=torch.long)
        vs = torch.tensor([float(v) / n for v in cnt.values()], dtype=torch.float32)
        t[ks] = vs
        _REF[key] = t.to(device)
    return _REF[key]


def uncode_score(conf, x0, lam, freq, alpha=ALPHA):
    ce = torch.clamp(-conf.float() * torch.log(freq[x0] + EPS), max=alpha)
    pos = torch.arange(conf.shape[0], device=conf.device, dtype=torch.float32)
    return torch.exp(-lam * pos) * ce


def _masked_score(conf, masked, x0, lam):
    s = uncode_score(conf, x0, lam, load_ref(os.environ["UNC_REF"], conf.device))
    return torch.where(masked, s, torch.full_like(s, float("-inf")))


def pol_ebunc(gamma, lam=0.25):
    lam = 0.25 if lam is None else float(lam)

    def f(conf, ent, masked, x0=None, cur=None):
        s = _masked_score(conf, masked, x0, lam)
        order = torch.argsort(s, descending=True)[: int(masked.sum())].tolist()
        stop = adas._eb_stop(gamma, ent)
        chosen = []
        for j in order:
            if chosen and stop(chosen, j):
                break
            chosen.append(j)
        sel = torch.zeros_like(masked)
        sel[chosen] = True
        return sel

    return f
