"""Freeze the candidate sentences and the review list before fitting the commit gate."""

import numpy as np
import torch
from pycocoevalcap.cider.cider import Cider
from runners.captioning.candidates.caption_model import restore
from runners.captioning.candidates.generate_candidates import original_captions
from runners.captioning.candidates.visual_cache import extract, load_features, rows_for
from runners.captioning.crossfit.crossfit import HERE
from runners.captioning.crossfit.paired import selected
from runners.captioning.events.event_policy import proba
from runners.captioning.events.event_policy import view as event_view
from runners.captioning.events.tiles import ROOT as EVENTS
from runners.captioning.facts.features import base, checkpoint, read, save
from runners.captioning.gate.train_evidence import OUT, STABLE
from runners.captioning.ranking.candidate_pool import CONSENSUS
from runners.captioning.ranking.candidate_pool import OUT as RANKING
from runners.captioning.ranking.candidate_pool import features_of, make_raw
from runners.captioning.ranking.ranker import select
from runners.captioning.ranking.recovery import recovery_inputs
from runners.captioning.routing.scene_ftg import combine, route

RULE_PATH = base.W / "routing/scene_rule.json"


def compact(pool):
    return {
        n: dict(options=row["options"], anchor=np.array(row["x"])[:, 0].tolist())
        for n, row in pool.items()
    }


@torch.inference_mode()
def global_candidates(split, names, lookup, fallback):
    bank = rows_for("train")
    ids, db = load_features("train")
    assert ids == [r["name"] for r in bank]
    if split == "train":

        assert all(not lookup[n]["changed"] for n in names)
        net = checkpoint()
        pieces = []
        for i in range(0, len(names), 16):
            batch = torch.stack([base.rgb(lookup[n]) for n in names[i : i + 16]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pieces.append(extract(net, batch))
        x = torch.cat(pieces).cuda()
        del net, pieces
    else:
        ids, allx = load_features(split)
        loc = {n: i for i, n in enumerate(ids)}
        x = allx[[loc[n] for n in names]]
        del allx
    model, vocab = restore()
    raw = make_raw(model, vocab, bank, db, names, x, fallback)
    return compact(features_of(bank, raw))


def freeze_candidates(split):
    dest = OUT / f"{split}_pool.json"
    if dest.exists():
        return
    rule = read(RULE_PATH)
    rows = selected(split, base.v.load_rows(base.ROOT / "data"))
    by = {r["name"]: r for r in rows}
    if split == "train":
        pool = {}
        for fold in range(5):
            raw = read(RANKING / "runs/seed4129_refs5" / f"fold{fold}.json")["data"]
            assert not pool.keys() & raw.keys()
            pool.update(compact(raw))
        assert set(pool) == {n for n, r in by.items() if r["changed"]}
        needed = sorted(by.keys() - pool.keys())
        names = sorted(by)
        baseline = {n: STABLE for n in names}
        direct = []
        review = names
    else:
        baseline = (
            select(read(RANKING / "cal_pool.json"), original_captions("cal"))
            if split == "cal"
            else read(CONSENSUS / f"{split}_captions.json")["combined"]
        )
        residual, mat, _, _ = recovery_inputs(split)
        assert set(residual) == {n for n, t in baseline.items() if base.normalize(t) in base.STABLE}

        order = np.argsort(residual)
        residual = [residual[i] for i in order]
        d, q = route(residual, mat["coarse"][order], rule, "uncertainty")
        direct = [n for n, t in zip(residual, d) if t]
        review = [n for n, t in zip(residual, q) if t]
        assert not set(direct) & set(review)
        names = needed = sorted(set(direct + review))
        pool = {}
    events = read(EVENTS / f"{split}_events.json")
    low = []
    high = []
    fallback = {}
    for n in names:
        record = read(HERE / (split + "_pairs") / (n + ".json"))
        prior = record["prior"]
        low.append(event_view(events[n]["coarse"]) + [prior["p"], prior["obj_p"], prior["act_p"]])
        high.append(event_view(events[n]["zoom"]))
        fallback[n] = record["choices"].get(
            "vision_natural", f"a {prior['obj']} was {prior['act']}."
        )
    lo = np.array(low)
    p = proba(lo, rule["coarse"])
    z = proba(combine(lo, np.array(high)), rule["zoom"])
    pool.update(global_candidates(split, needed, by, fallback))
    assert set(pool) == set(names)
    for n, a, b in zip(names, p, z):
        pool[n].update(p=float(a), zoom=float(b))
    if split == "train":

        ref = {n: [base.normalize(t) for t in by[n]["captions"]] for n in names}

        def values(texts):
            return np.array(
                Cider().compute_score(ref, {n: [base.normalize(t)] for n, t in zip(names, texts)})[
                    1
                ]
            )

        off = values([STABLE] * len(names))
        for j in range(max(len(r["options"]) for r in pool.values())):
            val = (
                values([pool[n]["options"][min(j, len(pool[n]["options"]) - 1)] for n in names])
                - off
            )
            for n, u in zip(names, val):
                if j < len(pool[n]["options"]):
                    pool[n].setdefault("reward", []).append(float(u))
    save(dest, dict(pool=pool, review=review, direct=direct, baseline=baseline))
    print(
        "candidate cache",
        split,
        len(names),
        "direct",
        len(direct),
        "reviewed",
        len(review),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for split in sys.argv[1:] or ["train", "cal", "val", "test"]:
        freeze_candidates(split)
