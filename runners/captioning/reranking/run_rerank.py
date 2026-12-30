"""Freeze a same-pool visual reranking rule on calibration and evaluate it unchanged."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from runners.captioning.candidates.caption_model import BOS, EOS, MAX, PAD, UNK, restore
from runners.captioning.candidates.evaluate_candidates import metrics
from runners.captioning.candidates.generate_candidates import (
    beam,
    descriptor,
    original_captions,
    overlap,
)
from runners.captioning.candidates.visual_cache import ROOT as PREVIOUS
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.crossfit.evaluate_value import compare
from runners.captioning.facts.features import base, read, save
from runners.captioning.reranking.visual_facts import OUT, claims, evidence, fact_score

GRID = (0.0, 0.015, 0.035, 0.07, 0.14, 0.28)
FORCED = 0.07


def mark(stage, **fields):
    save(OUT / "status.json", dict(stage=stage, at=time.strftime("%F %T %z"), **fields))
    print(stage, fields, flush=True)


def donor_map(size, seed):
    assert size > 1
    order = np.random.default_rng(seed).permutation(size)
    donor = np.empty(size, dtype=int)
    donor[order] = np.roll(order, 1)
    return donor


def ar_scores(model, memory, options, lookup):
    groups = [i for i, cs in enumerate(options) for c in cs]
    texts = [c for cs in options for c in cs]
    token = [[BOS, *[lookup.get(w, UNK) for w in t.split()], EOS] for t in texts]
    vals = []
    for start in range(0, len(token), 64):
        chunk = token[start : start + 64]
        data = memory[groups[start : start + len(chunk)]]
        width = min(MAX, max(map(len, chunk)) - 1)
        seq = torch.tensor([(t[:-1] + [PAD] * width)[:width] for t in chunk], device=memory.device)
        target = torch.tensor(
            [(t[1:] + [PAD] * width)[:width] for t in chunk], device=memory.device
        )
        raw = model.decode(data, seq).log_softmax(-1).gather(2, target.unsqueeze(-1)).squeeze(-1)
        scores = (raw * target.ne(PAD)).sum(1)
        for j, t in enumerate(chunk):
            for k in range(width, len(t) - 1):
                ctx = torch.tensor([t[k + 1 - MAX : k + 1]], device=memory.device)
                scores[j] += model.decode(data[j : j + 1], ctx)[0, -1].log_softmax(0)[t[k + 1]]
        length = scores.new_tensor([len(t) - 1 for t in chunk])
        vals.extend((scores / ((5 + length) / 6) ** 0.8).tolist())
    offsets = np.cumsum([0, *map(len, options)])
    return [vals[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


def retrieval(options, beam_texts, refs, weights):
    result = []
    for j, t in enumerate(options):
        local = sum(
            w * sum(overlap(t, r) for r in group) / len(group) for w, group in zip(weights, refs)
        )
        anchor = sum(overlap(t, u) for u in beam_texts) / len(beam_texts)
        result.append(0.78 * local + 0.22 * anchor - 0.008 * min(j, 4))
    return result


@torch.inference_mode()
def build_pool(split, model, vocab, bank, training):
    names, x = load_features(split)
    assert set(names).isdisjoint(r["name"] for r in training)
    old = original_captions(split)
    assert set(names) == set(old)
    routed = [i for i, n in enumerate(names) if base.normalize(old[n]) not in base.STABLE]
    donor_r = donor_map(len(routed), 5723)
    donor_v = donor_map(len(routed), 9317)
    imgs = evidence(x[routed])
    counts = read(OUT / "training.json")["direction_votes"]
    sims, idx = [], []
    for start in range(0, len(routed), 24):
        sk, ik = (descriptor(model, x[routed[start : start + 24]]) @ bank.T).topk(8)
        sims.extend((sk / 0.09).softmax(1).tolist())
        idx.extend(ik.tolist())
    rec = {}
    lookup = {w: i for i, w in enumerate(vocab)}
    prev = read(PREVIOUS / f"{split}_candidate_captions.json")
    assert set(prev) == {names[i] for i in routed}
    disagreement = []
    for start in range(0, len(routed), 24):
        batch = routed[start : start + 24]
        memory = model.encode(x[batch])
        beams = [
            [t for t in cs if t and t not in base.STABLE] or [base.normalize(old[names[i]])]
            for i, cs in zip(batch, beam(model, memory, vocab))
        ]
        options = [
            list(dict.fromkeys([*cs, base.normalize(old[names[i]])])) for i, cs in zip(batch, beams)
        ]
        ar = ar_scores(model, memory, options, lookup)
        for b, i in enumerate(batch):
            k = start + b
            n = names[i]
            cs = options[b]
            genuine = [training[j]["captions"] for j in idx[k]]
            shuffled = [training[j]["captions"] for j in idx[donor_r[k]]]
            raw = retrieval(cs, beams[b], genuine, sims[k])
            matches = (
                cs[int(np.argmax(raw))] == prev[n]["drafts"]["grounded_consensus"]
                and cs[0] == prev[n]["drafts"]["beam"]
            )
            if not matches:
                disagreement.append(n)
            rec[n] = dict(
                options=cs,
                beam_count=len(beams[b]),
                ar=ar[b],
                retrieval=raw,
                shuffled_retrieval=retrieval(cs, beams[b], shuffled, sims[k]),
                visual=[fact_score(t, imgs[k], counts) for t in cs],
                shuffled_visual=[fact_score(t, imgs[donor_v[k]], counts) for t in cs],
                neighbors=[training[j]["name"] for j in idx[k]],
                weights=sims[k],
                retrieval_donor=names[routed[donor_r[k]]],
                visual_donor=names[routed[donor_v[k]]],
            )
        mark("building " + split, done=start + len(batch), total=len(routed))
    if disagreement:
        save(OUT / f"{split}_replication_mismatches.json", disagreement)
        raise ValueError(f"{split} prior selection differs on {len(disagreement)} cases")
    save(OUT / f"{split}_pool.json", rec)
    return rec, old


def captions(rec, old, method, w=0.0):
    out = old.copy()
    for n, item in rec.items():
        if method == "top_beam":
            i = 0
        elif method in ("visual", "shuffled_visual"):
            score = np.array(item["retrieval"]) + w * np.array(item[method])
            i = int(score.argmax())
        else:
            i = int(np.argmax(item[method]))
        out[n] = item["options"][i]
    return out


def references(split, old):
    rows = rows_for(split)
    refs = {r["name"]: [base.normalize(c) for c in r["captions"]] for r in rows}
    assert set(refs) == set(old)
    return refs, np.array([bool(r["changed"]) for r in rows])


def freeze(rec, old):
    ref, _ = references("cal", old)
    trials = []
    for w in GRID:
        caps = captions(rec, old, "visual", w)
        report, _ = metrics(ref, caps)
        trials.append(dict(weight=w, **report))
    best = max(trials, key=lambda r: (r["CIDEr"], -r["weight"]))
    return dict(
        calibration=trials,
        chosen=best["weight"],
        criterion="max calibration CIDEr, ties to lower weight",
        fixed_nonzero=FORCED,
        n=len(ref),
        routed=len(rec),
    )


def report(split, rec, old, rule):
    ref, truth = references(split, old)
    w = rule["chosen"]
    arms = {a: captions(rec, old, a) for a in ("top_beam", "ar", "shuffled_retrieval", "retrieval")}
    arms["visual_calibrated"] = captions(rec, old, "visual", w)
    arms["shuffled_visual_calibrated"] = captions(rec, old, "shuffled_visual", w)
    arms["visual_fixed"] = captions(rec, old, "visual", FORCED)
    arms["shuffled_visual_fixed"] = captions(rec, old, "shuffled_visual", FORCED)
    routed = np.array([n in rec for n in ref])
    per = {}
    scores = {}
    for a, v in arms.items():
        assert all((base.normalize(v[n]) in base.STABLE) == (n not in rec) for n in ref)
        full, p = metrics(ref, v)
        full.update(
            OA=100 * float((truth == routed).mean()), changed_CIDEr_full_idf=float(p[truth].mean())
        )
        per[a] = p
        scores[a] = full
    ix = np.random.default_rng(329).integers(len(ref), size=(2000, len(ref)))
    comparisons = [
        ("retrieval", "shuffled_retrieval"),
        ("retrieval", "ar"),
        ("visual_calibrated", "retrieval"),
        ("visual_calibrated", "shuffled_visual_calibrated"),
        ("visual_fixed", "retrieval"),
        ("visual_fixed", "shuffled_visual_fixed"),
    ]
    paired = {}
    for a, b in comparisons:
        paired[a + "-" + b] = dict(
            **compare(per[a], per[b], ix),
            caption_differences=sum(arms[a][n] != arms[b][n] for n in ref),
        )

    best = per["retrieval"].copy()
    for rank in range(max(len(r["options"]) for r in rec.values())):
        hyp = {
            n: (rec[n]["options"][min(rank, len(rec[n]["options"]) - 1)] if n in rec else t)
            for n, t in old.items()
        }
        _, p = metrics(ref, hyp)
        best = np.maximum(best, p)
    summary = dict(
        n=len(ref),
        routed=len(rec),
        pool_size_mean=float(np.mean([len(r["options"]) for r in rec.values()])),
        parsed_any=sum(any(claims(t) for t in r["options"]) for r in rec.values()),
        visual_ranking_varies=sum(bool(np.ptp(r["visual"]) > 1e-6) for r in rec.values()),
        offline_oracle_CIDEr=float(best.mean()),
        weight=w,
        arms=scores,
        paired=paired,
    )
    save(OUT / f"{split}_refs.json", ref)
    save(OUT / f"{split}_captions.json", arms)
    save(OUT / f"{split}_metrics.json", summary)
    mark(
        "finished " + split,
        primary_CIDEr=scores["visual_calibrated"]["CIDEr"],
        baseline_CIDEr=scores["retrieval"]["CIDEr"],
    )


def main():
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    proto = dict(
        grid=GRID,
        forced=FORCED,
        primary="calibrated visual + existing retrieval vs existing retrieval",
        controls=[
            "generator AR score",
            "top beam",
            "permuted neighbor lists",
            "permuted visual facts",
        ],
        training="train images only; object masks plus multi-reference action consensus; internal loss for early stopping",
        evaluation="freeze before val, then previously consulted full official test; image-pair bootstrap with fixed corpus IDF",
        hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(__file__).with_name("visual_facts.py"),
                PREVIOUS / "caption_best.pt",
            )
        },
    )
    save(OUT / "protocol.json", proto)
    model, vocab = restore()
    with torch.inference_mode():
        names, x = load_features("train")
        training = rows_for("train")
        assert names == [r["name"] for r in training]
        bank = torch.cat([descriptor(model, b) for b in x.split(80)])
        del x
    for split in ("cal", "val", "test"):
        cache = OUT / f"{split}_pool.json"
        if cache.is_file():
            rec, old = read(cache), original_captions(split)
            assert set(rec) == {n for n, t in old.items() if base.normalize(t) not in base.STABLE}
        else:
            rec, old = build_pool(split, model, vocab, bank, training)
        if split == "cal":
            if not (OUT / "frozen.json").is_file():
                save(OUT / "frozen.json", freeze(rec, old))
            rule = read(OUT / "frozen.json")
            mark("calibration frozen", weight=rule["chosen"])
        else:
            report(split, rec, old, read(OUT / "frozen.json"))
    mark("complete")


if __name__ == "__main__":
    main()
