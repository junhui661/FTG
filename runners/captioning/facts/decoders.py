"""Paired native sampling, two-position rescheduling, and fact-conditioned FTG."""

import hashlib

import torch
from runners.captioning.facts.features import base
from runners.captioning.facts.verifier import ACTS, OBJS, facts

v = base.v
WORDS = {
    "building": {"building", "buildings", "house", "houses", "villa", "villas"},
    "road": {"road", "roads", "street", "streets", "highway", "highways"},
    "added": {"new", "added", "built", "constructed", "appeared", "appears"},
    "removed": {"removed", "demolished", "disappeared", "razed"},
    "expanded": {"expanded", "widened", "extended", "broadened"},
}


def instrument():
    state = {}

    def sample(*args, **kwargs):
        return v.block_diffusion_generate(*args, fact_gate=state["gate"], **kwargs)

    return state, sample


class Vocabulary:
    def __init__(self, net):
        self.words = [
            s.strip().lower()
            for s in net.tok.batch_decode(
                [[i] for i in range(len(net.tok))], clean_up_tokenization_spaces=False
            )
        ]
        self.special = set(net.tok.all_special_ids) | {v.MASK, *v.EOS}
        self.lex = base.FACT | set.union(*WORDS.values())
        self.ids = {
            k: [i for i, w in enumerate(self.words) if i not in self.special and w in words]
            for k, words in {**WORDS, "neg": base.NEG}.items()
        }


class Gate:
    def __init__(self, mode, name, pred, eligible, vocab, prefix_len):
        self.mode, self.pred, self.eligible = mode, pred, eligible
        self.vocab, self.prefix_len = vocab, prefix_len
        self.seed = int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)
        self.early_negative = False
        self.conflict = False
        self.joint_possible = False
        self.joint_in_bias = False
        self.held = None
        self.bias_steps = 0

    def window(self, cur, proposal, block):
        start = block * v.BLOCK - self.prefix_len
        draft = torch.where(cur == v.MASK, proposal, cur)[0].tolist()
        positions = []
        for j, t in enumerate(draft):
            if start + j < 0:
                continue
            if start + j >= 24 or t in v.EOS:
                break
            if t not in self.vocab.special and t < len(self.vocab.words):
                positions.append(j)
        return positions, draft

    def adjust(self, cur, proposal, conf, logits, block, step):
        if block * v.BLOCK >= self.prefix_len + 24:
            return proposal, conf
        pos, draft = self.window(cur, proposal, block)
        words = {self.vocab.words[draft[j]] for j in pos}
        neg = bool(words & base.NEG)
        self.early_negative |= neg
        other = set.union(*(WORDS[o] for o in OBJS if o != self.pred["obj"]))
        opposite = set.union(*(WORDS[a] for a in ACTS if a != self.pred["act"]))
        self.conflict |= bool(self.eligible and (neg or words & (other | opposite)))
        if self.mode not in ("bias", "guided") or not self.conflict or self.bias_steps >= 3:
            return proposal, conf
        idx = [j for j in pos if int(cur[0, j]) == v.MASK]
        if not idx:
            return proposal, conf
        raw = logits[0, idx].float()
        for key, alpha in (("neg", -2.5), (self.pred["obj"], 1.5), (self.pred["act"], 1.5)):
            raw[:, self.vocab.ids[key]] += alpha
        ids = raw.argmax(1)
        pr = raw.softmax(-1).gather(1, ids[:, None]).flatten()
        out = proposal.clone()
        outconf = conf.clone()
        out[0, idx] = ids
        outconf[0, idx] = pr.to(outconf.dtype)
        self.bias_steps += 1
        return out, outconf

    def commit(self, cur, proposal, conf, selected, block, step):
        if self.held or step >= v.BLOCK - 1 or block * v.BLOCK >= self.prefix_len + 24:
            return selected
        pos, draft = self.window(cur, proposal, block)
        open_pos = [
            j for j in pos if int(cur[0, j]) == v.MASK and self.vocab.words[draft[j]].isalpha()
        ]
        active = [j for j in open_pos if bool(selected[0, j])]
        fact = [j for j in active if self.vocab.words[draft[j]] in self.vocab.lex]
        if len(active) < 2 or not fact or len(open_pos) < 3:
            return selected
        self.joint_possible = True
        self.joint_in_bias |= self.conflict
        if self.mode not in ("joint", "random", "guided") or (
            self.mode == "guided" and not self.conflict
        ):
            return selected
        if self.mode == "random":
            hold = sorted(
                active,
                key=lambda j: hashlib.sha256(f"{self.seed}|{block}|{step}|{j}".encode()).digest(),
            )[:2]
        else:
            hold = (fact + [j for j in active if j not in fact])[:2]
        keep = selected.clone()
        keep[0, hold] = False
        rest = [j for j in open_pos if j not in hold]
        replacement = None
        if not any(bool(keep[0, j]) for j in rest):
            replacement = max(rest, key=lambda j: float(conf[0, j]))
            keep[0, replacement] = True
        self.held = dict(block=block, step=step, positions=hold, extra_context_pos=replacement)
        return keep


def run(net, visual, scope, fn, gate, prefix=None):
    prefix = net.prefix if prefix is None else prefix
    scope["gate"] = gate
    torch.manual_seed(42)
    ids = fn(
        net,
        {"input_ids": prefix[None], "pixel_values": visual},
        mask_id=v.MASK,
        gen_length=64 - (len(prefix) - len(net.prefix)),
        block_length=v.BLOCK,
        denoising_steps=v.BLOCK,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        remasking_strategy="low_confidence_dynamic",
        confidence_threshold=0.7,
        stopping_criteria_idx=list(v.EOS),
    )[0, len(net.prefix) :].tolist()
    end = next((i for i, t in enumerate(ids) if t in (*v.EOS, v.MASK)), len(ids))
    return net.tok.decode(ids[:end], skip_special_tokens=True).strip()


def decode_row(net, row, pred, router, vocab, scope, fn):
    name = row["name"]
    vis, _ = net.visual_prefix(base.rgb(row).unsqueeze(0))
    high_obj = pred["obj_p"] >= router["min_obj_p"] and pred["act_p"] >= router["min_act_p"]
    eligible = pred["p"] > router["thresholds"]["p"] and high_obj
    pooled = pred["pooled"] > router["thresholds"]["pooled"] and high_obj
    work = {}
    traces = {}

    def branch(mode, prefix=None, tag=None):
        gate = Gate(mode, name, pred, eligible, vocab, len(net.prefix))
        key = tag or mode
        calls = [0]

        def count(*_):
            calls[0] += 1

        h = net.register_forward_pre_hook(count)
        try:
            text = run(net, vis, scope, fn, gate, prefix)
        finally:
            h.remove()
        work[key] = calls[0]
        traces[key] = dict(
            held=gate.held, bias_steps=gate.bias_steps, early_negative=gate.early_negative
        )
        return text, gate

    a, g = branch("native")
    out = {"A": a}
    for arm, mode in (("J", "joint"), ("R", "random")):
        out[arm] = branch(mode)[0] if g.joint_possible else a
    biased, h = branch("bias") if g.conflict else (a, g)
    out["biased"] = biased
    out["guided"] = branch("guided")[0] if g.conflict and h.joint_in_bias else biased
    stable = base.normalize(a) in base.STABLE
    obj, act = pred["obj"], pred["act"]
    seeds = {
        "object": "a " + obj,
        "plan": {
            "added": "a new " + obj,
            "removed": "a " + obj + " was removed",
            "expanded": "a " + obj + " was widened",
        }[act],
    }
    candidates = {}
    if (stable or g.early_negative) and (pooled or eligible):
        for k, s in seeds.items():
            prefix = torch.cat(
                [net.prefix, net.prefix.new_tensor(net.tok.encode(s, add_special_tokens=False))]
            )
            text = branch("plain", prefix, k)[0]
            found, action = facts(text)
            if found == {obj} and action == {act}:
                candidates[k] = text
    for arm, k, flag in (
        ("Ppool", "plan", pooled and stable),
        ("Pobj", "object", eligible and stable),
        ("Eobj", "object", eligible and g.early_negative),
        ("Pplan", "plan", eligible and stable),
        ("Eplan", "plan", eligible and g.early_negative),
    ):
        out[arm] = candidates.get(k, a) if flag else a
    return dict(
        name=name,
        arms=out,
        eligible=eligible,
        pooled=pooled,
        candidates=candidates,
        trace=traces,
        actual_decodes=work,
    )
