"""Fit on LEVIR training/calibration and run incremental RGB reviews after CONSENSUS."""

import argparse
import math

import numpy as np
import torch
from runners.captioning.candidates.caption_model import restore
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.crossfit.crossfit import HERE as CROSSFIT
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.events.event_policy import proba, view
from runners.captioning.events.local_head import FOLDS, EventHead, predict
from runners.captioning.events.tiles import BOXES, EDGE
from runners.captioning.events.tiles import ROOT as EVENTS
from runners.captioning.facts.features import base, checkpoint, encode, read, save
from runners.captioning.ranking.candidate_pool import CONSENSUS
from runners.captioning.ranking.candidate_pool import OUT as RANKING
from runners.captioning.ranking.candidate_pool import features_of, make_raw
from runners.captioning.ranking.ranker import evaluate, select
from runners.captioning.ranking.recovery import recovery_inputs
from runners.captioning.routing.scene_ftg import resolve, route, train_gain, upper_cut
from utils.paths import stage

OUT = stage("routing")
POLICIES = ("ftg", "uncertainty", "random")


def freeze():
    names, mat, by, _ = recovery_inputs("train")
    y = np.array([by[n]["changed"] for n in names], bool)
    rule = dict(
        read(RANKING / "recovery_rules.json")["models"],
        gain=train_gain(names, mat, y),
        review_fraction=0.25,
    )
    names, mat, by, _ = recovery_inputs("cal")
    neg = np.array([not by[n]["changed"] for n in names])
    nneg = int(neg.sum())
    p = proba(mat["coarse"], rule["coarse"])
    hi = proba(mat["zoom"], rule["zoom"])
    rule["direct_cut"] = upper_cut(p, neg, math.floor(0.005 * nneg))
    rule["coarse_only_cut"] = upper_cut(p, neg, math.floor(0.01 * nneg))
    cuts = {}
    detail = {}
    for policy in POLICIES:
        direct, review = route(names, mat["coarse"], rule, policy)
        left = math.floor(0.01 * nneg) - int((direct & neg).sum())
        cuts[policy] = upper_cut(hi, review & neg, left)
        if not np.isfinite(cuts[policy]):
            cuts[policy] = -1.0
        detail[policy] = dict(
            reviews=int(review.sum()),
            false_positives=int(((direct | (review & (hi >= cuts[policy]))) & neg).sum()),
        )
    rule.update(zoom_cuts=cuts, calibration=detail)
    save(OUT / "scene_rule.json", rule)


class LiveEvidence:
    def __init__(self, split):
        self.rows = {r["name"]: r for r in rows_for(split)}
        self.split = split
        self.net = None
        self.heads = []
        self.captioner = None
        self.calls = []

    @torch.inference_mode()
    def zoom(self, names):
        self.calls.extend(names)
        if self.net is None:
            self.net = checkpoint()
            for k in range(FOLDS):
                head = EventHead().cuda().eval()
                head.load_state_dict(torch.load(EVENTS / f"zoom_{k}.pt", weights_only=True))
                self.heads.append(head)
        out = {}
        for start in range(0, len(names), 8):
            sub = names[start : start + 8]
            batch = torch.stack([base.rgb(self.rows[n]) for n in sub])
            patches = torch.stack(
                [batch[:, :, :, y : y + EDGE, x : x + EDGE] for y, x in BOXES], 1
            ).flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = torch.cat([encode(self.net, b) for b in patches.split(16)]).cuda()
            z = z.reshape(len(sub), 4, *z.shape[1:])
            for k, head in enumerate(self.heads):
                ix = torch.tensor(
                    [i for i, n in enumerate(sub) if bucket(n, "fresh-event-fold", FOLDS) == k],
                    device="cuda",
                    dtype=torch.long,
                )
                out.update(predict(head, z, ix, sub))
        return out

    def describe(self, names):

        if self.captioner is None:
            self.captioner, self.vocab = restore()
            self.train = rows_for("train")
            ids, self.db = load_features("train")
            assert ids == [r["name"] for r in self.train]
            ids, self.x = load_features(self.split)
            self.loc = {n: i for i, n in enumerate(ids)}
            self.text = {}
        missing = sorted(set(names) - self.text.keys())
        if missing:
            fallback = {}
            for n in missing:
                r = read(CROSSFIT / (self.split + "_pairs") / (n + ".json"))
                prior = r["prior"]
                fallback[n] = r["choices"].get(
                    "vision_natural", f"a {prior['obj']} was {prior['act']}."
                )
            raw = make_raw(
                self.captioner,
                self.vocab,
                self.train,
                self.db,
                missing,
                self.x[[self.loc[n] for n in missing]],
                fallback,
            )
            self.text.update(select(features_of(self.train, raw), {}))
        return {n: self.text[n] for n in names}


def report(split, rule):
    backend = LiveEvidence(split)
    caps = read(CONSENSUS / f"{split}_captions.json")["combined"]

    cache = read(EVENTS / f"{split}_events.json")
    names = sorted(n for n, t in caps.items() if base.normalize(t) in base.STABLE)
    low = {}
    for n in names:
        prior = read(CROSSFIT / (split + "_pairs") / (n + ".json"))["prior"]
        low[n] = view(cache[n]["coarse"]) + [prior["p"], prior["obj_p"], prior["act_p"]]
    del cache
    arms = {"CONSENSUS": caps, "coarse_only": caps.copy()}
    trace = {}
    co = proba(np.array([low[n] for n in names]), rule["coarse"])
    ids = [n for n, s in zip(names, co) if s >= rule["coarse_only_cut"]]
    if ids:
        arms["coarse_only"].update(backend.describe(ids))
    for policy in POLICIES:
        backend.calls.clear()
        arms[policy], trace[policy] = resolve(
            caps, low, rule, backend.zoom, backend.describe, policy
        )
        assert trace[policy]["reviewed"] == backend.calls
        trace[policy]["new_crop_pairs"] = len(BOXES) * len(backend.calls)
    assert len({r["new_crop_pairs"] for r in trace.values()}) == 1
    save(OUT / f"{split}_routing.json", trace)
    refs = {n: [base.normalize(t) for t in r["captions"]] for n, r in backend.rows.items()}
    truth = {n: r["changed"] for n, r in backend.rows.items()}
    evaluate(
        OUT,
        split,
        refs,
        arms,
        truth,
        extra=(("ftg", "uncertainty"), ("ftg", "random"), ("ftg", "coarse_only")),
    )
    print(split, "finished", len(backend.calls), "reviews per arm", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "val", "test", "all"))
    s = p.parse_args().stage
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if s in ("fit", "all"):
        freeze()
    for split in ("val", "test"):
        if s in (split, "all"):
            report(split, read(OUT / "scene_rule.json"))
