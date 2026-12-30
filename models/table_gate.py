from collections import Counter

import torch

EOS = (151645, 151643)
MASK = 151669
BLOCK = 8


class Gate:
    def __init__(self, arm, digits, tau=0.8):
        self.tau = tau
        self.tip = None
        self.arm = arm
        self.digits = digits
        self.stats = Counter()
        self.event = None
        self.next_pos = None

    def __call__(
        self, model, cur, proposal, conf, selected, block, step, prompt_len, attn, posids, cache
    ):
        if self.next_pos is not None:
            p = self.next_pos
            self.event["next_proposal"] = int(proposal[0, p])
            self.next_pos = None
        if self.event is not None or step >= BLOCK - 1:
            return selected
        start = block * BLOCK
        active = selected[0].nonzero().flatten().tolist()
        effective = torch.where(selected, proposal, cur)[0].tolist()
        stop = next(
            (p for p, t in enumerate(effective) if start + p >= prompt_len and t in EOS), BLOCK
        )
        digits = [
            p
            for p in active
            if start + p >= prompt_len and p < stop and int(proposal[0, p]) in self.digits
        ]
        self.stats["digits"] += len(digits)
        if len(active) < 2 or not digits:
            return selected
        self.stats["parallel_digits"] += len(digits)
        weak = [
            p
            for p in digits
            if float(conf[0, p]) < self.tau and (self.tip is None or self.tip == p)
        ]
        if not weak:
            return selected
        p = min(weak, key=lambda k: float(conf[0, k]))
        rest = selected.clone()
        rest[0, p] = False
        old = int(proposal[0, p])
        self.event = dict(
            block=block,
            step=step,
            pos=p,
            old=old,
            conf=float(conf[0, p]),
            deferred=False,
            has_other_visible_word=any(q != p and q < stop for q in active),
            state=[cur.tolist(), proposal.tolist(), selected.tolist()],
        )
        if self.arm != "delay" and self.arm != "opportunity":
            return selected
        if self.arm == "opportunity":
            hypothetical = torch.where(rest, proposal, cur)
            probe = model(
                hypothetical,
                attention_mask=attn,
                position_ids=posids,
                past_key_values=cache,
                use_cache=True,
                store_kv=False,
            ).logits[0, p]
            alt = int(probe.argmax())
            self.event["preview"] = alt
            if alt == old or alt not in self.digits:
                return selected
        self.event["deferred"] = True
        self.next_pos = p
        return rest
