import math

import torch
import torch.nn.functional as F


class _Base:
    def reset(self, gen_length=None):
        self.prev_top1 = None
        self.streak = None
        self.stats = dict(steps=0, base=0, extra=0, gated=0, fb_empty=0, fb_gate=0, escape=0)

    def _update_streak(self, x0_all):

        if self.streak is None or self.prev_top1 is None:
            self.streak = torch.ones_like(x0_all, dtype=torch.long)
        else:
            self.streak = torch.where(
                x0_all == self.prev_top1, self.streak + 1, torch.ones_like(self.streak)
            )
        self.prev_top1 = x0_all.clone()


class TACGLLaDA(_Base):

    def __init__(
        self,
        conf_threshold=0.9,
        guidance_weight=0.3,
        ema_decay=0.95,
        rerank_lambda=0.05,
        extra_conf_floor=0.8,
        extra_ratio=0.25,
        extra_max=2,
        allow_empty_base=1,
        min_streak=3,
        escape=0.95,
        k_budget=1,
        base=None,
    ):
        self.thr, self.w, self.a, self.lam = (
            float(conf_threshold),
            float(guidance_weight),
            float(ema_decay),
            float(rerank_lambda),
        )
        self.floor, self.ratio, self.emax, self.allow_empty = (
            float(extra_conf_floor),
            float(extra_ratio),
            int(extra_max),
            int(allow_empty_base),
        )
        self.min_streak, self.escape, self.k_budget = int(min_streak), float(escape), int(k_budget)
        self.base = base
        self.reset()

    def reset(self, gen_length=None):
        super().reset(gen_length)
        self.ema = None
        self.prev_logits = None

    def observe(self, logits_gen, a, b):
        l64 = logits_gen.to(torch.float64)
        if self.a > 0:
            if self.ema is None:
                self.ema = l64.clone()
            proxy = self.ema
        else:
            proxy = self.prev_logits if self.prev_logits is not None else l64
        p_all = F.softmax(l64, dim=-1)
        x0_all = torch.argmax(p_all, dim=-1)
        lb, pb, xb = l64[a:b], proxy[a:b], x0_all[a:b].unsqueeze(-1)
        guided = pb + (1.0 + self.w) * (lb - pb)
        cond = p_all[a:b].gather(-1, xb).squeeze(-1)
        prev_on = F.softmax(pb, dim=-1).gather(-1, xb).squeeze(-1)
        guided_on = F.softmax(guided, dim=-1).gather(-1, xb).squeeze(-1)
        self.cond = cond
        self.score = cond + self.lam * torch.clamp(guided_on - prev_on, min=0.0)
        self.x0b = x0_all[a:b]
        self._update_streak(x0_all)
        self.sb = self.streak[a:b]

        if self.a <= 0:
            self.prev_logits = l64
        else:
            self.ema = self.a * self.ema + (1.0 - self.a) * l64

    def __call__(self, conf, ent, masked, x0=None, cur=None):
        cond, score, st = self.cond, self.score, self.stats
        st["steps"] += 1
        if self.base is None:
            base = (cond > self.thr) & masked
            ready = base.clone()
            nb = int(base.sum())
            st["base"] += nb
            near = masked & (cond > self.floor) & (cond <= self.thr)
            if not (nb <= 0 and self.allow_empty <= 0):
                budget = min(self.emax, max(0, int(math.ceil(self.ratio * float(max(nb, 1))))))
                idx = torch.where(near)[0]
                if budget > 0 and len(idx) > 0:
                    _, rel = torch.topk(score[idx], k=min(budget, len(idx)))
                    ready[idx[rel]] = True
                    st["extra"] += int(min(budget, len(idx)))
        else:
            ready = self.base(conf, ent, masked, x0) & masked
            st["base"] += int(ready.sum())
        if ready.any():
            backbone = ready
        else:
            backbone = torch.zeros_like(masked)
            if self.k_budget > 0 and masked.any():
                fb = torch.where(masked, score, torch.full_like(score, -math.inf))
                _, fi = torch.topk(fb, k=min(self.k_budget, int(masked.sum())))
                backbone[fi] = True
        gate = ((self.sb >= self.min_streak) | (cond >= self.escape)) & masked
        st["escape"] += int(
            (backbone & (cond >= self.escape) & ~(self.sb >= self.min_streak)).sum()
        )
        sel = backbone & gate
        st["gated"] += int((backbone & ~gate).sum())
        if not sel.any():
            if backbone.any():
                st["fb_gate" if ready.any() else "fb_empty"] += 1
                c = torch.where(backbone, score, torch.full_like(score, -math.inf))
                sel = torch.zeros_like(masked)
                sel[torch.argmax(c)] = True
            elif masked.any():
                c = torch.where(masked, score, torch.full_like(score, -math.inf))
                sel = torch.zeros_like(masked)
                sel[torch.argmax(c)] = True
        return sel


def _top_p_logits(logits, top_p):

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    rm = cumulative_probs > top_p
    rm[..., 1:] = rm[..., :-1].clone()
    rm[..., 0] = 0
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_indices, rm)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


class TACGDream(_Base):

    def __init__(
        self,
        conf_threshold=0.9,
        rerank_lambda=0.02,
        extra_conf_floor=0.85,
        extra_ratio=0.05,
        extra_max=1,
        allow_empty_base=0,
        min_streak=4,
        escape=0.97,
        fb="sample",
        temperature=0.2,
        top_p=0.95,
    ):
        self.thr, self.lam, self.floor = (
            float(conf_threshold),
            float(rerank_lambda),
            float(extra_conf_floor),
        )
        self.ratio, self.emax, self.allow_empty = (
            float(extra_ratio),
            int(extra_max),
            int(allow_empty_base),
        )
        self.min_streak, self.escape = int(min_streak), float(escape)
        self.fb, self.T, self.top_p = fb, float(temperature), top_p
        self.reset()

    def reset(self, gen_length=None):
        super().reset(gen_length)
        self.p_prev = None

    def observe(self, logits_gen, a, b):
        self.raw_blk = logits_gen[a:b]
        p_all = F.softmax(logits_gen.to(torch.float64), dim=-1)
        x0_all = torch.argmax(p_all, dim=-1)
        xb = x0_all[a:b].unsqueeze(-1)
        cc = p_all[a:b].gather(-1, xb).squeeze(-1)
        prev = (
            self.p_prev[a:b].gather(-1, xb).squeeze(-1)
            if self.p_prev is not None
            else torch.zeros_like(cc)
        )
        self.cc = cc
        self.bonus = torch.clamp(cc - prev, min=0.0)
        self.x0b = x0_all[a:b]
        self.p_prev = p_all
        self._update_streak(x0_all)
        self.sb = self.streak[a:b]

    def __call__(self, conf, ent, masked, x0=None, cur=None):
        cc, st = self.cc, self.stats
        st["steps"] += 1
        base = (cc >= self.thr) & masked
        hist = (self.sb >= self.min_streak) & masked
        esc = (cc >= self.escape) & masked
        score = torch.where((cc >= self.floor) & masked, cc + self.lam * self.bonus, cc)
        ready = base.clone()
        nb = int(base.sum())
        st["base"] += nb
        near = masked & hist & (cc >= self.floor) & (cc < self.thr)
        if not (nb <= 0 and self.allow_empty <= 0):
            budget = min(self.emax, max(0, int(math.ceil(self.ratio * float(max(nb, 1))))))
            idx = torch.where(near)[0]
            if budget > 0 and len(idx) > 0:
                _, rel = torch.topk(score[idx], k=min(budget, len(idx)))
                ready[idx[rel]] = True
                st["extra"] += int(min(budget, len(idx)))
        ready = ready | esc
        if ready.any():
            return ready
        st["fb_empty"] += 1
        mpos = torch.where(masked)[0]
        if self.fb == "sample":
            lg = self.raw_blk[mpos]
            if self.T > 0:
                lg = lg / self.T
            if self.top_p is not None and self.top_p < 1:
                lg = _top_p_logits(lg, self.top_p)
            probs = torch.softmax(lg, dim=-1)
            if self.T > 0:
                try:
                    import torch.distributions as dists

                    s = dists.Categorical(probs=probs).sample()
                    cfb = torch.gather(probs, -1, s.unsqueeze(-1)).squeeze(-1)
                except Exception:
                    cfb = probs.max(dim=-1).values
            else:
                cfb = probs.max(dim=-1).values
        else:
            cfb = cc[mpos]
        sel = torch.zeros_like(masked)
        sel[mpos[torch.argmax(cfb)]] = True
        return sel
