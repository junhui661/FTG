"""Caption drafts, training-only visual neighbors and paired content-word commitment orders."""

import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from runners.captioning.candidates.caption_model import (
    BOS,
    EOS,
    MASK,
    MAX,
    PAD,
    UNK,
    groups,
    restore,
)
from runners.captioning.candidates.visual_cache import ROOT, load_features, rows_for
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.facts.features import base, read, save
from torch.nn import functional as F

K = 6
DRAFTS = ("beam", "consensus", "grounded_consensus")


def original_captions(split):
    events_root = base.W / "events"
    if split != "cal":
        return read(events_root / f"{split}_online_0.005_captions.json")["online"]
    from runners.captioning.events.event_policy import get_scores, load_data

    f = read(events_root / "frozen.json")
    _, original, names, _, shared, features = load_data("cal")
    scores, _ = get_scores(names, features, f["models"], f["coarse_cut"])
    out = original.copy()
    for n, z in zip(names, scores["targeted"]):
        if z >= f["thresholds"]["0.005"]["targeted"]:
            out[n] = shared[n]
    return out


@lru_cache(maxsize=50000)
def grams(text):
    w = base.normalize(text).split()
    return tuple(Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1)) for n in range(1, 5))


@lru_cache(maxsize=100000)
def overlap(a, b):
    scores = []
    for x, y in zip(grams(a), grams(b)):
        denom = sum(x.values()) + sum(y.values())
        scores.append(2 * sum((x & y).values()) / max(1, denom))
    return sum(scores) / 4


def beam(model, mem, vocab):
    b = len(mem)
    device = mem.device
    memory = mem.repeat_interleave(K, 0)
    ids = torch.full((b, K, 1), BOS, device=device, dtype=torch.long)
    raw = torch.full((b, K), -1e9, device=device)
    raw[:, 0] = 0
    done = torch.zeros_like(raw, dtype=torch.bool)
    length = torch.zeros_like(raw)
    for step in range(MAX - 2):
        flat = ids.reshape(b * K, -1)
        prob = model.decode(memory, flat)[:, -1].log_softmax(-1).reshape(b, K, -1)
        prob[:, :, [BOS, UNK, MASK, PAD]] = -1e9
        if step < 3:
            prob[:, :, EOS] = -1e9

        if step >= 3:
            old = flat.unfold(1, 3, 1)
            where = (old[:, :, :2] == flat[:, -2:, None].transpose(1, 2)).all(-1).nonzero()
            if len(where):
                prob.view(b * K, -1)[where[:, 0], old[where[:, 0], where[:, 1], 2]] = -1e9
        prob = prob.masked_fill(done.unsqueeze(-1), -1e9)
        prob[:, :, EOS] = torch.where(done, 0.0, prob[:, :, EOS])
        lengths = length + (~done).float()
        v = raw[:, :, None] + prob
        rank = v / (((5 + lengths[:, :, None]) / 6) ** 0.8)
        at = rank.flatten(1).topk(K).indices
        parent = at // len(vocab)
        word = at % len(vocab)
        raw = v.flatten(1).gather(1, at)
        length = lengths.gather(1, parent)
        done = done.gather(1, parent) | word.eq(EOS)
        ids = torch.cat(
            (ids.gather(1, parent[:, :, None].expand(-1, -1, ids.shape[-1])), word[:, :, None]), -1
        )
        if done.all():
            break

    def text(seq):
        out = []
        for token in seq[1:]:
            if token == EOS:
                break
            out.append(vocab[token])
        return " ".join(out)

    return [list(dict.fromkeys(text(seq) for seq in item)) for item in ids.tolist()]


def descriptor(model, x):
    mem = model.encode(x)
    weights = x[:, :, -2:].float().sum(-1).clamp_min(0.01).unsqueeze(-1)
    loc = (mem * weights).sum(1) / weights.sum(1)
    return F.normalize(torch.cat((F.normalize(mem.mean(1)), F.normalize(loc)), 1))


def drafts(cands, native, neighbors):
    original = base.normalize(native)
    cands = [t for t in cands if t and t not in base.STABLE] or [original]
    ct = len(cands)
    cons = [sum(overlap(t, u) for u in cands if t != u) / max(1, ct - 1) for t in cands]
    consensus = cands[max(range(ct), key=lambda j: cons[j] - 0.045 * j)]
    options = list(dict.fromkeys([*cands, original]))

    def utility(t):
        j = cands.index(t) if t in cands else ct
        local = sum(w * sum(overlap(t, s) for s in refs) / len(refs) for w, refs in neighbors)
        anchor = sum(overlap(t, u) for u in cands) / ct
        return 0.78 * local + 0.22 * anchor - 0.008 * min(j, 4)

    return dict(beam=cands[0], consensus=consensus, grounded_consensus=max(options, key=utility))


def prepare_words(vocab):
    classes = groups(vocab)
    group = {i: k for k, g in enumerate(classes) for i in g}
    return {w: i for i, w in enumerate(vocab)}, classes, group


def revise(model, mem, text, look, name):
    ids, g, category = look
    words = text.split()
    lexical = [ids.get(w, UNK) for w in words]
    positions = [j + 1 for j, i in enumerate(lexical) if i in category]
    if len(words) > MAX - 2 or len({category[lexical[p - 1]] for p in positions}) < 2:
        return None
    seq = mem.new_tensor([BOS, *lexical, EOS], dtype=torch.long)[None]
    ar = model.decode(mem, seq[:, :-1]).log_softmax(-1)
    priority = sorted(positions, key=lambda p: float(ar[0, p - 1, seq[0, p]]))
    p = priority[0]
    q = next(j for j in priority if category[lexical[j - 1]] != category[lexical[p - 1]])
    pos = sorted((p, q))
    gid = [category[lexical[j - 1]] for j in pos]
    masked = seq.clone()
    masked[:, pos] = MASK
    first = model.decode(mem, masked, True)[0, pos]

    def choose(raw, j):
        legal = g[gid[j]]
        old = lexical[pos[j] - 1]
        sc = raw[legal].clone()
        sc[legal.index(old)] += 0.35
        pr = sc.softmax(0)
        return (
            legal[int(pr.argmax())],
            float(-(pr * pr.clamp_min(1e-10).log()).sum() / math.log(len(legal))),
            float(pr[legal.index(old)]),
        )

    proposals = [choose(first[j], j) for j in range(2)]
    second = masked.repeat(2, 1)
    second[0, pos[0]] = proposals[0][0]
    second[1, pos[1]] = proposals[1][0]
    nxt = model.decode(mem.expand(2, -1, -1), second, True)
    i, j = proposals[0][0], proposals[1][0]
    choices = dict(
        parallel=(i, j),
        first=(i, choose(nxt[0, pos[1]], 1)[0]),
        second=(choose(nxt[1, pos[0]], 0)[0], j),
    )
    inv = {v: k for k, v in ids.items() if v in {v for pair in choices.values() for v in pair}}
    out = {"keep": text}
    for a, pair in choices.items():
        w = words.copy()
        for index, v in zip(pos, pair):
            w[index - 1] = inv[v]
        out[a] = " ".join(w)
    h = [k[1] for k in proposals]
    out["confidence"] = out["first" if h[0] <= h[1] else "second"]
    out["random"] = out[("first", "second")[bucket(name, "refine-order", 2)]]
    features = [
        *h,
        proposals[0][2],
        proposals[1][2],
        *[float(np.clip(float(ar[0, p - 1, seq[0, p]]), -10, 0)) for p in pos],
        len(words) / MAX,
        (pos[1] - pos[0]) / MAX,
        *[float(k == gid[j]) for j in range(2) for k in range(len(g))],
    ]
    return dict(texts=out, features=features)


@torch.inference_mode()
def generate(split):
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    model, vocab = restore()
    lookup = prepare_words(vocab)
    names, x = load_features(split)
    caps = original_captions(split)
    assert set(names) == set(caps)
    train, tr = load_features("train")
    bank_rows = rows_for("train")
    assert train == [r["name"] for r in bank_rows]
    bank = torch.cat([descriptor(model, p) for p in tr.split(80)])
    del tr
    ids = [i for i, n in enumerate(names) if base.normalize(caps[n]) not in base.STABLE]
    records = {}
    start = time.monotonic()
    for ix in range(0, len(ids), 24):
        group = ids[ix : ix + 24]
        feat = x[group]
        mem = model.encode(feat)
        cands = beam(model, mem, vocab)
        sims, near = (descriptor(model, feat) @ bank.T).topk(8)
        weights = (sims / 0.09).softmax(1).tolist()
        for i, j in enumerate(group):
            n = names[j]
            refs = [(w, bank_rows[a]["captions"]) for w, a in zip(weights[i], near[i].tolist())]
            variants = drafts(cands[i], caps[n], refs)
            edits = {
                t: revise(model, mem[i : i + 1], t, lookup, n)
                for t in sorted(set(variants.values()))
            }
            records[n] = dict(drafts=variants, edits=edits)
        save(
            ROOT / f"{split}_decode_progress.json",
            dict(done=ix + len(group), total=len(ids), seconds=time.monotonic() - start),
        )
    save(ROOT / f"{split}_candidate_captions.json", records)
    print(split, "generated", len(records), flush=True)
