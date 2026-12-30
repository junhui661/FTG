import torch
from third_party.pact.pact import PACT


def pol_pact(tau, gap=8):
    rule = PACT(tau=float(tau), gap=int(8 if gap is None else gap))

    def f(conf, ent, masked, x0=None):
        sel = torch.zeros_like(masked)
        chosen = rule.select_row(conf.float(), masked)
        sel[chosen] = True
        return sel

    return f
