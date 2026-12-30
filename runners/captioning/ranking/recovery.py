import math

import numpy as np
import torch
from runners.captioning.candidates.caption_model import restore
from runners.captioning.candidates.evaluate_candidates import MODES, metrics
from runners.captioning.candidates.generate_candidates import (
    original_captions,
    prepare_words,
    revise,
)
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.crossfit.evaluate_value import predict
from runners.captioning.events.event_policy import (
    fit_logit,
    get_scores,
    load_data,
    matrix,
    proba,
)
from runners.captioning.facts.features import base, read, save
from runners.captioning.ranking.candidate_pool import (
    CANDIDATES,
    CONSENSUS,
    OUT,
    features_of,
    make_raw,
)
from runners.captioning.ranking.ranker import evaluate, refs_for, select


def recovery_inputs(split):
    rows, original, names, by, shared, features = load_data(split)
    if split == "train":
        f = read(base.W / "events/frozen.json")
        scores, _ = get_scores(names, features, f["models"], f["coarse_cut"])
        names = [
            n for n, z in zip(names, scores["targeted"]) if z < f["thresholds"]["0.005"]["targeted"]
        ]
    else:
        old = original_captions(split)
        names = [n for n in names if base.normalize(old[n]) in base.STABLE]
        assert set(names) == {n for n, t in old.items() if base.normalize(t) in base.STABLE}
    a, b = matrix(names, features)
    return names, {"coarse": a, "zoom": b}, by, shared


def prepare_recovery():
    names, mat, by, _ = recovery_inputs("train")
    y = np.array([by[n]["changed"] for n in names], dtype=float)
    models = {k: fit_logit(x, y) for k, x in mat.items()}
    cal, mat, by, _ = recovery_inputs("cal")
    neg = np.array([not by[n]["changed"] for n in cal])
    assert neg.sum() > 100
    rules = {}
    for k, model in models.items():
        prob = proba(mat[k], model)
        neg_scores = np.sort(prob[neg])[::-1]
        for cap in (0.005, 0.01, 0.02):
            cut = np.nextafter(neg_scores[int(math.floor(cap * len(neg_scores)))], np.inf)
            rules[k + str(cap)] = dict(head=k, cut=float(cut), cal_budget=cap)
    save(
        OUT / "recovery_rules.json",
        dict(models=models, rules=rules, fit=len(names), cal_negative=int(neg.sum())),
    )
    model, vocab = restore()
    db, dx = load_features("train")
    rows = rows_for("train")
    assert db == [r["name"] for r in rows]
    for s in ("cal", "val", "test"):
        names, mat, by, shared = recovery_inputs(s)
        flags = {}
        for k, r in rules.items():
            scores = proba(mat[r["head"]], models[r["head"]])
            flags[k] = [n for n, p in zip(names, scores) if p >= r["cut"]]
        union = sorted(set().union(*map(set, flags.values())))
        allnames, x = load_features(s)
        idx = {n: i for i, n in enumerate(allnames)}
        data = {}
        if union:
            raw = make_raw(model, vocab, rows, dx, union, x[[idx[n] for n in union]], shared)
            data = features_of(rows, raw)
        save(OUT / f"{s}_recovery.json", dict(flags=flags, captions=select(data, {})))
    ref = refs_for("cal")
    cached = read(OUT / "cal_recovery.json")
    base_caps = select(read(OUT / "cal_pool.json"), original_captions("cal"))
    arms = recovery_arms(base_caps, cached)
    trials = {k: metrics(ref, v)[0] for k, v in arms.items()}
    selected = max(trials, key=lambda k: trials[k]["CIDEr"])
    save(OUT / "recovery_frozen.json", dict(selected=selected, calibration=trials))


def recovery_arms(base_caps, cache):
    arms = {"off": base_caps}
    for k, ids in cache["flags"].items():
        v = base_caps.copy()
        for n in ids:
            v[n] = cache["captions"][n]
        arms[k] = v
    return arms


@torch.inference_mode()
def ftg_arms(names, x, source, candidate_names, model, vocab, rule):
    lookup = prepare_words(vocab)
    arms = {
        k: source.copy()
        for k in (
            "off",
            "ftg",
            "parallel_matched",
            "random_matched",
            "confidence_all",
            "parallel_all",
        )
    }
    eligible = active = 0
    at = {n: i for i, n in enumerate(names)}
    routed = list(candidate_names)
    for start in range(0, len(routed), 32):
        sub = routed[start : start + 32]
        mem = model.encode(x[[at[n] for n in sub]])
        for j, n in enumerate(sub):
            edit = revise(model, mem[j : j + 1], source[n], lookup, n)
            if not edit:
                continue
            eligible += 1
            gains = predict(edit["features"], rule["model"])
            mode = MODES[int(np.argmax(gains)) + 1] if max(gains) > rule["threshold"] else "keep"
            active += int(mode != "keep")
            t = edit["texts"]
            for a, how in (
                ("ftg", mode),
                ("parallel_matched", "keep" if mode == "keep" else "parallel"),
                ("random_matched", "random" if mode in ("first", "second") else mode),
                ("confidence_all", "confidence"),
                ("parallel_all", "parallel"),
            ):
                arms[a][n] = t[how]
    return arms, dict(
        routed=len(routed),
        eligible=eligible,
        gate_active=active,
        budget="same candidate list and same cached model calls for every compared arm, including discarded off outputs",
    )


def rank_drafts(folder, split):
    p = folder / f"{split}_rank_captions.json"
    if p.exists():
        return read(p), "rank_frozen"
    if split == "dubai":
        caps = select(read(OUT / "dubai_pool.json"), {})
    else:
        caps = read(CONSENSUS / f"{split}_captions.json")["combined"]
    return {"CONSENSUS": caps, "rank_frozen": caps}, "consensus_fallback"


def run_ftg(folder):
    model, vocab = restore()
    rule = read(CANDIDATES / "frozen_rule.json")
    for s in ("val", "test", "dubai"):
        if s == "dubai" and not (OUT / "dubai_features.pt").exists():
            continue
        report, source_type = rank_drafts(folder, s)
        if s == "dubai":
            shard = torch.load(OUT / "dubai_features.pt", weights_only=True)
            names, x = shard["names"], shard["x"].cuda()
            refs = read(OUT / "dubai_refs.json")
            truth = None
        else:
            names, x = load_features(s)
            refs = refs_for(s)
            truth = {r["name"]: r["changed"] for r in rows_for(s)}
        pool = read(OUT / f"{s}_pool.json")
        arms, counts = ftg_arms(names, x, report["rank_frozen"], pool, model, vocab, rule)
        evaluate(
            folder,
            s + "_ftg",
            refs,
            arms,
            truth,
            primary="off",
            extra=(
                ("ftg", "parallel_matched"),
                ("ftg", "random_matched"),
                ("confidence_all", "parallel_all"),
            ),
        )
        save(folder / (s + "_ftg_counts.json"), dict(**counts, source=source_type))


def run_recovery(folder):
    chosen = read(OUT / "recovery_frozen.json")["selected"]
    for s in ("val", "test"):
        report, source_type = rank_drafts(folder, s)
        cache = read(OUT / f"{s}_recovery.json")
        arms = recovery_arms(report["CONSENSUS"], cache)
        arms["rank_only"] = report["rank_frozen"]
        arms["combined"] = recovery_arms(report["rank_frozen"], cache)[chosen]
        arms["recovery_selected"] = arms[chosen]
        truth = {r["name"]: r["changed"] for r in rows_for(s)}
        evaluate(
            folder,
            s + "_recovery",
            refs_for(s),
            arms,
            truth,
            primary="off",
            extra=(("combined", "rank_only"),),
        )
        save(folder / (s + "_recovery_source.json"), dict(source=source_type))
