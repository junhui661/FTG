"""Pairwise rankers with scene-grouped OOF supervision and calibration-only selection."""

import functools
import subprocess
from pathlib import Path

import numpy as np
import torch
from runners.captioning.candidates.evaluate_candidates import metrics
from runners.captioning.candidates.generate_candidates import original_captions, overlap
from runners.captioning.candidates.visual_cache import rows_for
from runners.captioning.crossfit.evaluate_value import compare
from runners.captioning.facts.features import base, read, save
from runners.captioning.ranking.candidate_pool import OUT
from torch import nn
from torch.nn import functional as F

COLS = {
    "linear": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "mlp": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "balanced": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "no_visual": [1, 2, 3, 5, 6, 7, 8, 9, 10],
    "no_neighbors": [1, 4, 6, 7, 8],
}


def refs_for(split):
    return {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows_for(split)}


def supervised(pool):
    from pycocoevalcap.cider.cider import Cider

    refs = refs_for("train")
    assert set(refs) == set(pool)
    names = list(pool)
    ref = {n: refs[n] for n in names}
    width = max(len(r["options"]) for r in pool.values())
    y = []
    for j in range(width):
        pred = {n: [pool[n]["options"][min(j, len(pool[n]["options"]) - 1)]] for n in names}
        _, each = Cider().compute_score(ref, pred)
        y.append(each)
    scores = np.stack(y, axis=1)
    return {n: scores[i, : len(pool[n]["options"])] for i, n in enumerate(names)}, refs


def net_for(kind, dim):
    if kind == "linear":
        return nn.Linear(dim, 1, bias=False)
    return nn.Sequential(nn.Linear(dim, 48), nn.GELU(), nn.Dropout(0.10), nn.Linear(48, 1))


def pack_inputs(pool, names, cols):
    groups = []
    for n in names:
        raw = np.asarray(pool[n]["x"])[:, cols]
        groups.append(np.concatenate([raw, raw - raw.mean(0)], axis=1))
    return groups


def fit(pool, utility, refs, kind, seed):
    torch.manual_seed(seed)
    names = list(pool)
    g = pack_inputs(pool, names, COLS[kind])
    flat = np.concatenate(g)
    mu = flat.mean(0)
    sd = flat.std(0).clip(0.035)
    x = torch.tensor(((flat - mu) / sd).clip(-8, 8), device="cuda", dtype=torch.float)
    pairs = []
    weights = []
    start = 0
    for n, items in zip(names, g):
        y = np.asarray(utility[n])
        if kind == "balanced":
            y = 0.5 * y + 2.5 * np.array(
                [np.mean([overlap(t, r) for r in refs[n]]) for t in pool[n]["options"]]
            )
        local = []
        for i in range(len(y)):
            for j in range(i):
                gap = y[i] - y[j]
                if abs(gap) > 0.015:
                    pos, neg = (i, j) if gap > 0 else (j, i)
                    local.append((start + pos, start + neg, min(abs(gap), 2.0)))
        for pos, neg, w in local:
            pairs.append([pos, neg])
            weights.append(w / len(local))
        start += len(items)
    ij = torch.tensor(pairs, device="cuda")
    w = torch.tensor(weights, device="cuda", dtype=torch.float)
    w = w / w.mean()
    model = net_for(kind, x.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    for _ in range(22):
        model.train()
        for ix in torch.randperm(len(w), device="cuda").split(768):
            score = model(x[ij[ix]]).squeeze(-1)
            loss = (F.softplus(score[:, 1] - score[:, 0]) * w[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return dict(
        cols=COLS[kind],
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        mean=mu.tolist(),
        std=sd.tolist(),
        pairs=len(pairs),
        kind=kind,
    )


@torch.inference_mode()
def utilities(pool, spec):
    names = list(pool)
    groups = pack_inputs(pool, names, spec["cols"])
    x = (np.concatenate(groups) - np.array(spec["mean"])) / np.array(spec["std"])
    model = net_for(spec["kind"], x.shape[1]).cuda().eval()
    model.load_state_dict(spec["state"])
    out = (
        model(torch.tensor(x.clip(-8, 8), device="cuda", dtype=torch.float)).flatten().cpu().numpy()
    )
    return dict(zip(names, np.split(out, np.cumsum([len(g) for g in groups])[:-1])))


def norm(v):
    v = np.array(v)
    return (v - v.mean()) / max(v.std(), 1e-6)


def select(pool, old, u=None, beta=0.0):
    out = old.copy()
    for n, r in pool.items():
        anchor = norm(np.asarray(r["x"])[:, 0])
        sc = anchor if not beta else (1 - beta) * anchor + beta * norm(u[n])
        out[n] = r["options"][int(np.argmax(sc))]
    return out


def freeze(specs):
    pool = read(OUT / "cal_pool.json")
    old = original_captions("cal")
    refs = refs_for("cal")
    score_cache = {}

    def score(caps):
        key = tuple(caps[n] for n in refs)
        if key not in score_cache:
            score_cache[key] = metrics(refs, caps)[0]
        return score_cache[key]

    baseline = score(select(pool, old))
    trials = []
    for name in ("linear", "mlp", "balanced"):
        u = utilities(pool, specs[name])
        for beta in (0.25, 0.5, 1.0):
            vals = score(select(pool, old, u, beta))
            trials.append(dict(kind=name, beta=beta, **vals))
    allowed = [dict(kind="linear", beta=0.0, **baseline)] + [
        t for t in trials if t["CIDEr"] >= baseline["CIDEr"]
    ]
    best = max(allowed, key=lambda t: sum(t[k] for k in ("BLEU4", "CIDEr", "ROUGE_L")))
    return dict(main=best, trials=trials, baseline=baseline)


def rank_arms(pool, old, specs, rule):
    arms = {"CONSENSUS": select(pool, old)}
    for k, v in specs.items():
        u = utilities(pool, v)
        arms[k + "_alone"] = select(pool, old, u, 1.0)
        if k == rule["main"]["kind"]:
            arms["rank_frozen"] = select(pool, old, u, rule["main"]["beta"])
    return arms


class Meteor:
    def __init__(self):

        java = "java"
        from pycocoevalcap import meteor as meteor_package

        jar = Path(next(iter(meteor_package.__path__))) / "meteor-1.5.jar"
        self.p = subprocess.Popen(
            [str(java), "-Xmx1600M", "-jar", jar.name, "-", "-", "-stdio", "-l", "en", "-norm"],
            cwd=jar.parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def command(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    @functools.lru_cache(maxsize=50000)
    def stat(self, ref, hyp):
        self.command(" ||| ".join(("SCORE", *ref, hyp)))
        v = self.p.stdout.readline().strip()
        if not v:
            raise ValueError("empty METEOR alignment")
        return v

    def score(self, refs, cs):
        self.command(
            "EVAL ||| "
            + " ||| ".join(self.stat(tuple(ref), base.normalize(cs[n])) for n, ref in refs.items())
        )
        for _ in refs:
            float(self.p.stdout.readline())
        return 100 * float(self.p.stdout.readline())

    def close(self):
        self.p.terminate()
        self.p.wait()


def evaluate(folder, label, refs, arms, truth=None, primary="CONSENSUS", full=True, extra=()):
    save(folder / (label + "_captions.json"), arms)
    ix = np.random.default_rng(329).integers(len(refs), size=(2000, len(refs)))
    out = {}
    per = {}
    cache = {}
    m = Meteor() if full else None
    try:
        for key, cs in arms.items():
            assert set(cs) == set(refs)
            ids = tuple(base.normalize(cs[n]) for n in refs)
            if ids not in cache:
                values, arr = metrics(refs, cs)
                if m:
                    values["METEOR"] = m.score(refs, cs)
                if truth is not None:
                    gt = np.array([truth[n] for n in refs])
                    p = np.array([t not in base.STABLE for t in ids])
                    values.update(
                        OA=100 * float((p == gt).mean()),
                        recall=100 * float(p[gt].mean()),
                        false_positives=int(p[~gt].sum()),
                        missed=int((~p[gt]).sum()),
                    )
                cache[ids] = (values, arr)
            out[key], per[key] = cache[ids]
    finally:
        if m:
            m.close()
    pairs = [(k, primary) for k in arms if k != primary] + list(extra)
    diff = {
        a
        + "-"
        + b: dict(**compare(per[a], per[b], ix), edited=sum(arms[a][n] != arms[b][n] for n in refs))
        for a, b in pairs
    }
    save(folder / (label + "_metrics.json"), dict(n=len(refs), arms=out, paired=diff))
