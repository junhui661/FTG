"""Collect native FTG forks, freeze a value predictor, evaluate online on disjoint questions."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from models import policies as adas
from models import tokens as decode
from models.decoding import llada_generate
from preprocess.language import convert
from utils.language import (
    ROOT,
    dev_indices,
    load_model,
    prompt_ids,
    ram_guard,
    score_gsm8k,
)

BLOCK, GEN, MASK, EOS = 32, 256, 126336, [126081, 126348]
FEATURES = [
    "block",
    "step_in_block",
    "masked_frac",
    "proposed",
    "held",
    "mean_conf",
    "min_conf",
    "digit_frac",
    "duplicate_frac",
    "has_history",
    "flip_last",
    "flip_two_steps",
    "neighbor_mask_frac",
]
ARMS = ["eb", "original", "learned", "random_rate"]


def save(path, item):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(item, allow_nan=False))
    os.replace(temp, path)


def predict(weights, x):
    return float(np.dot(x, weights["slope"]) + weights["offset"])


class Gate:
    def __init__(self, mode, weights=None, seed=0):
        self.mode, self.weights = mode, weights
        self.rng = random.Random(seed)
        self.eb = adas.entropy_bound(10)
        self.native = adas.fragile_gate(self.propose, 0.8, review_gain=self.value)
        self.history = []
        self.block_start = None
        self.records = []
        self.offers = self.retained = 0

    def propose(self, conf, ent, masked, pred):
        self.proposed = self.eb(conf, ent, masked, pred)
        return self.proposed

    def value(self, conf, ent, masked, pred, cur):
        proposed = self.proposed
        eff = torch.where(masked, pred, cur)
        dup = torch.zeros_like(masked)
        dup[1:] |= eff[1:] == eff[:-1]
        dup[:-1] |= eff[1:] == eff[:-1]
        digit = decode.NUM_MASK[pred]
        held = proposed & (digit | dup) & (conf < 0.8)
        if not (proposed & ~held).any():

            best = torch.argmax(conf.masked_fill(~masked, -torch.inf))
            held[best] = False
        self.offer = None
        keep = True
        if held.any():
            p = held.nonzero().flatten()
            near = torch.cat([p[p > 0] - 1, p[p < BLOCK - 1] + 1]).unique()
            flips = [float((pred[p] != h[p]).float().mean()) for h in self.history]
            x = [
                self.block,
                self.within,
                float(masked.float().mean()),
                int(proposed.sum()),
                len(p),
                float(conf[p].mean()),
                float(conf[p].min()),
                float(digit[p].float().mean()),
                float(dup[p].float().mean()),
                len(self.history),
                flips[-1] if flips else 0.0,
                np.mean(flips) if flips else 0.0,
                float(masked[near].float().mean()),
            ]
            self.offer = dict(
                x=list(map(float, x)),
                held=p.tolist(),
                proposed=proposed.nonzero().flatten().tolist(),
            )
            if self.mode == "learned":
                keep = predict(self.weights, x) > 0
            elif self.mode == "random_rate":
                keep = self.rng.random() < self.weights["keep_rate"]
            self.offers += 1
            self.retained += int(keep)
        self.history = (self.history + [pred.clone()])[-2:]
        return torch.full_like(conf, 1.0 if keep else 0.0)

    def policy(self, conf, ent, masked, pred, cur):

        start = adas.CAP.BLOCK[0]
        if self.block_start != start:
            self.block = 0 if self.block_start is None else self.block + 1
            self.block_start, self.within, self.history = start, 0, []
        sel = self.native(conf, ent, masked, pred, cur)
        if self.mode == "collect":
            self.records.append(self.offer)
        self.within += 1
        return sel


def scored(tok, x, plen, gold):
    ids = x[0, plen:].tolist()
    end = next((j for j, v in enumerate(ids) if v in EOS), len(ids))
    text = tok.decode(ids[:end], skip_special_tokens=True)
    return text, bool(score_gsm8k(text, gold)), min(end, GEN - 1) // BLOCK


def fork(model, state, plen, trace, start, offer, cancel, ref):

    x = state.clone()
    native = adas.ftg(10, 0.8)
    debt = calls = 0
    for t in range(start, len(trace)):
        step = trace[t]
        s = plen + BLOCK * step["block"]
        cur = x[0, s : s + BLOCK]
        masked = cur == MASK
        prob = model(x).logits[0, s : s + BLOCK].float().softmax(-1)
        conf, pred = prob.max(-1)
        ent = -(prob * prob.clamp_min(1e-12).log()).sum(-1)
        chosen = native(conf, ent, masked, pred, cur=cur)
        actual = chosen.nonzero().flatten().tolist()
        if t == start:
            assert actual == step["pos"]
        if cancel and t == start:
            positions = sorted(set(actual) | set(offer["held"]))
            assert positions == offer["proposed"]
        else:

            remaining = step["remaining"]
            available = int(masked.sum())
            k = min(available - remaining, max(1, len(step["pos"]) - debt))
            assert k >= 1
            rank = conf.masked_fill(~masked, -torch.inf) + chosen.float() * 2
            positions = torch.argsort(rank, descending=True, stable=True)[:k].tolist()
        debt += len(positions) - len(step["pos"])
        cur[positions] = pred[positions]
        if not cancel:
            assert sorted(positions) == step["pos"] and cur[step["pos"]].tolist() == step["tok"]
        if step["remaining"] == 0:
            assert debt == 0 and not (cur == MASK).any()
        calls += 1
    assert calls == len(trace) - start
    if not cancel:
        assert torch.equal(x, ref)
    return x, calls


def collect(model, tok, pid, idx, gold, archive, verify):
    gate = Gate("collect")
    ref, nfe, trace = llada_generate(model, pid, GEN, BLOCK, gate.policy, MASK, [-1], trace=True)
    plen = pid.shape[1]
    text, keep_ok, last = scored(tok, ref, plen, gold)
    native_nfe = sum(s["block"] <= last for s in trace)
    assert nfe == len(trace) == len(gate.records)
    archived = archive[idx]
    same = [text == archived["text"], keep_ok == archived["ok"], native_nfe == archived["nfe"]]
    if verify:
        assert all(same), (idx, same)
    left = 0
    candidates = []
    for t in reversed(range(nfe)):
        s = trace[t]
        if t == nfe - 1 or trace[t + 1]["block"] != s["block"]:
            left = 0
        s["remaining"] = left
        left += 1
        offer = gate.records[t]
        if (
            offer
            and s["block"] <= last
            and s["n_masked_before"] - len(offer["proposed"]) >= s["remaining"]
        ):
            candidates.append(t)
    rng = random.Random(32941 + idx)
    selected = rng.sample(candidates, min(3, len(candidates)))
    x = torch.full_like(ref, MASK)
    x[:, :plen] = pid
    labels = []
    for t, step in enumerate(trace):
        if t in selected:
            offer = gate.records[t]
            if verify:
                fork(model, x, plen, trace, t, offer, False, ref)
            early, calls = fork(model, x, plen, trace, t, offer, True, ref)
            _, early_ok, _ = scored(tok, early, plen, gold)
            labels.append(
                dict(
                    **offer,
                    step=t,
                    keep=keep_ok,
                    cancel=early_ok,
                    net_keep=int(keep_ok) - int(early_ok),
                    suffix_nfe=calls,
                    native_suffix_nfe=nfe - t,
                )
            )
        offset = plen + step["block"] * BLOCK
        x[0, [offset + p for p in step["pos"]]] = torch.tensor(step["tok"], device=x.device)
    assert torch.equal(x, ref)
    return dict(
        archive_agreement=same,
        native_ok=keep_ok,
        native_nfe=native_nfe,
        eligible=len(candidates),
        offers=sum(g is not None and s["block"] <= last for g, s in zip(gate.records, trace)),
        labels=labels,
        replay_checked=bool(verify and labels),
    )


def fit(rows):
    pairs = [(row, a) for row in rows for a in row["labels"]]
    x = np.array([a["x"] for _, a in pairs])
    y = np.array([a["net_keep"] for _, a in pairs])
    w = np.array([1 / len(row["labels"]) for row, _ in pairs])
    center = np.average(x, weights=w, axis=0)
    scale = np.sqrt(np.average((x - center) ** 2, weights=w, axis=0))
    scale[scale < 1e-8] = 1
    z = (x - center) / scale
    mean = np.average(y, weights=w)
    beta = np.linalg.solve(z.T @ (w[:, None] * z) + 40 * np.eye(z.shape[1]), z.T @ (w * (y - mean)))
    slope = beta / scale
    return dict(
        slope=slope.tolist(),
        offset=float(mean - center @ slope),
        keep_rate=float(np.average((z @ beta + mean) > 0, weights=w)),
        train_states=len(y),
        feature_order=FEATURES,
    )


def deploy(model, tok, pid, idx, gold, weights):
    modes = ARMS.copy()
    random.Random(937 + idx).shuffle(modes)
    results = {}
    for mode in modes:
        gate = Gate(mode, weights, seed=21917 + idx)
        policy = (
            gate.policy
            if mode in ("learned", "random_rate")
            else (adas.entropy_bound(10) if mode == "eb" else adas.ftg(10, 0.8))
        )
        torch.cuda.synchronize()
        begin = time.monotonic()
        out, nfe, _ = llada_generate(model, pid, GEN, BLOCK, policy, MASK, EOS)
        torch.cuda.synchronize()
        seconds = time.monotonic() - begin
        text, ok, _ = scored(tok, out, pid.shape[1], gold)
        results[mode] = dict(
            ok=ok, nfe=nfe, text=text, seconds=seconds, offers=gate.offers, retained=gate.retained
        )
    return results


def read_json(path):
    return json.loads(path.read_text())


def interval(values):
    v = np.array(values, dtype=float)
    means = np.random.default_rng(783).choice(v, (5000, len(v))).mean(1)
    return [float(v.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def run(out, training, smoke):
    raw = training.read_bytes()
    data = [json.loads(l) for l in raw.splitlines()]
    assert len(data) == 7473
    dev = dev_indices(len(data))
    pool = list(range(len(data)))
    random.Random(0).shuffle(pool)
    train, test = (dev[:3], dev[-2:]) if smoke else (dev[:400], sorted(pool[3000:3300]))
    assert not set(train) & set(test)
    protocol = dict(
        train=train,
        evaluation=test,
        features=FEATURES,
        max_forks=3,
        gamma=10,
        tau=0.8,
        block=BLOCK,
        gen=GEN,
        ridge=40,
        threshold=0,
        stage1="paired fixed per-block pass count; uniform among feasible offers",
        stage2="natural native termination; paired accuracy and NFE vs original",
        data_sha256=hashlib.sha256(raw).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out.mkdir(exist_ok=True, parents=True)
    path = out / "protocol.json"
    if path.exists():
        assert read_json(path) == protocol
    else:
        save(path, protocol)
    model, tok = load_model("llada8b")
    decode.set_num_mask(tok, getattr(model.config, "vocab_size", None))
    archive_file = Path(ROOT) / "gsm8k_llada8b_ftg_g10_t0.8_train/predictions.jsonl"
    archive = {
        r["i"]: r for line in archive_file.read_text().splitlines() if (r := json.loads(line))
    }
    weights = None
    for stage, ids in (("collect", train), ("evaluate", test)):
        folder = out / stage
        folder.mkdir(exist_ok=True)
        for num, idx in enumerate(ids):
            dest = folder / f"q{idx:05d}.json"
            if dest.exists():
                continue
            ram_guard()
            begin = time.monotonic()
            item = data[idx]

            row = convert("gsm8k", item)
            pid = prompt_ids(tok, row["q"])
            gold = row["gold"]
            with torch.inference_mode():
                rec = (
                    collect(model, tok, pid, idx, gold, archive, num < 3)
                    if stage == "collect"
                    else deploy(model, tok, pid, idx, gold, weights)
                )
            row = dict(i=idx, seconds=round(time.monotonic() - begin, 3), **rec)
            save(dest, row)
            print(stage, num + 1, "/", len(ids), "i", idx, "sec", row["seconds"], flush=True)
        rows = [read_json(folder / f"q{i:05d}.json") for i in ids]
        if stage == "collect":
            labels = [a for r in rows for a in r["labels"]]
            assert labels and all(a["suffix_nfe"] == a["native_suffix_nfe"] for a in labels)
            weights = fit(rows)
            save(out / "frozen_weights.json", weights)
            save(
                out / "fork_summary.json",
                dict(
                    questions=len(rows),
                    states=len(labels),
                    available=sum(r["offers"] for r in rows),
                    feasible=sum(r["eligible"] for r in rows),
                    keep_wins=sum(a["net_keep"] == 1 for a in labels),
                    cancel_wins=sum(a["net_keep"] == -1 for a in labels),
                    ties=sum(a["net_keep"] == 0 for a in labels),
                    archive_exact=sum(all(r["archive_agreement"]) for r in rows),
                ),
            )
            print("predictor frozen", flush=True)
        else:
            report = {}
            for arm in ARMS:
                deltas = [int(r[arm]["ok"]) - int(r["original"]["ok"]) for r in rows]
                report[arm] = dict(
                    correct=sum(r[arm]["ok"] for r in rows),
                    acc_pct=100 * np.mean([r[arm]["ok"] for r in rows]),
                    mean_nfe=np.mean([r[arm]["nfe"] for r in rows]),
                    mean_seconds=np.mean([r[arm]["seconds"] for r in rows]),
                    fixed=deltas.count(1),
                    broken=deltas.count(-1),
                    accuracy_delta_pp_ci=interval([100 * d for d in deltas]),
                    nfe_delta_ci=interval([r[arm]["nfe"] - r["original"]["nfe"] for r in rows]),
                )
            save(out / "summary.json", dict(n=len(rows), arms=report))
            print("finished", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.out, args.train, args.smoke)
