"""SDAR block selection with optional numeric preview."""

from collections import Counter

import torch
from models.baselines.tacg import TACGLLaDA
from models.table_gate import BLOCK, MASK, Gate


class TablePolicy:
    def __init__(self, method, digits, preview, tau=0.8):
        self.gate = Gate("opportunity" if preview else "native", digits, tau)
        self.name = method
        self.stats = Counter()
        if method == "tacg":
            self.hist = TACGLLaDA(conf_threshold=0.9)

    def select(self, net, cur, x, p, base, step, mask, pos, cache, logits):
        M = MASK
        free = cur.eq(M)
        L = cur.size(1)
        assert L == BLOCK and cur.size(0) == 1
        self.stats["steps"] += 1

        def probe(y, attn=mask, position=pos):
            before = cache.get_seq_length()
            z = net(
                y,
                attention_mask=attn,
                position_ids=position,
                past_key_values=cache,
                use_cache=True,
                store_kv=False,
            ).logits
            assert cache.get_seq_length() == before
            self.stats["extra_calls"] += 1
            return z

        if self.name == "native":
            return base
        elif self.name == "tacg":
            if step == 0:
                self.hist.reset()
            self.hist.observe(logits[0], 0, L)
            sel = self.hist(p[0], None, free[0], x[0]).unsqueeze(0)
            self.stats["promoted_vs_native"] += int((sel & ~base).sum())
            self.stats["withheld_vs_native"] += int((base & ~sel).sum())
        elif self.name == "s2d2":
            # Span routing. With greedy draft and verifier, accept matching prefix
            # and use the verifier token on the first mismatch.
            left = free[0].nonzero().flatten().tolist()
            a = left[0]
            b = a + 1
            while b in left:
                b += 1
            if b - a < 4:
                self.stats["short_span"] += 1
                return base
            self.verified = True
            filled = torch.where(free, x, cur)
            y = torch.cat([filled, torch.full_like(cur, M)], 1)
            prev = mask.shape[-1] - L
            assert prev == cache.get_seq_length()
            att = torch.ones((1, 2 * L, prev + 2 * L), device=x.device, dtype=torch.bool)
            eye = torch.eye(L, dtype=torch.bool, device=x.device)
            att[0, :L, prev : prev + L] = torch.ones_like(eye).tril()
            att[0, :L, prev + L :] = False
            att[0, L:, prev : prev + L] = torch.ones_like(eye).tril(-1)
            att[0, L:, prev + L :] = eye
            z = probe(y, att, torch.cat([pos, pos], 1))[0, L + a : L + b].float()

            # Top-1 truncation, including tied maxima, as in native sampling.
            def top1(t):
                return torch.softmax(t.masked_fill(t < t.amax(-1, keepdim=True), -torch.inf), -1)

            q = top1(z)
            proposed = x[0, a:b]
            ratio = (
                q.gather(1, proposed[:, None]).flatten() / p[0, a:b].float().clamp_min(1e-12)
            ).clamp_max(1)
            reject = (torch.rand_like(ratio) >= ratio).nonzero().flatten()
            end = b
            if len(reject):
                j = int(reject[0])
                end = a + j + 1
                delta = (q[j] - top1(logits[0, a + j].float())).clamp_min(0)
                x[0, a + j] = torch.multinomial(delta if delta.sum() > 0 else q[j], 1)[0]
                self.corrected = (a + j, z[j].softmax(-1)[x[0, a + j]])
                self.stats["corrections"] += 1
            sel = torch.zeros_like(free)
            sel[0, a:end] = True
        else:
            raise ValueError(self.name)
        assert sel.any() and not (sel & ~free).any()
        return sel

    def __call__(self, net, cur, x, p, base, block, step, prompt, mask, pos, cache, logits):
        self.verified = False
        self.corrected = None
        chosen = self.select(net, cur, x, p, base, step, mask, pos, cache, logits)
        self.gate.tip = None
        if self.verified:
            self.gate.tip = int(chosen[0].nonzero()[-1].item())
            if self.corrected is not None:
                j, c = self.corrected
                assert j == self.gate.tip
                p = p.float().clone()
                p[0, j] = c
        n = cache.get_seq_length()
        has_event = self.gate.event is not None
        sel = self.gate(net, cur, x, p, chosen, block, step, prompt, mask, pos, cache)
        assert cache.get_seq_length() == n
        assert sel.any() and not (sel & ~chosen).any()
        if not has_event and self.gate.event is not None and "preview" in self.gate.event:
            self.stats["preview"] = 1
            self.stats["extra_calls"] += 1
            self.stats["deferred"] = int(self.gate.event["deferred"])
            self.stats["verified_preview"] = int(self.verified)
            self.stats["correction_preview"] = int(self.corrected is not None)
        if self.verified:
            idx = sel[0].nonzero().flatten()
            assert int(idx[-1] - idx[0]) + 1 == len(idx)
        return sel
