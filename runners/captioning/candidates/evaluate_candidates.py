"""Freeze model and word scheduling on calibration, then report matched caption metrics."""

import hashlib
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from runners.captioning.candidates.generate_candidates import (
    DRAFTS,
    generate,
    original_captions,
    overlap,
)
from runners.captioning.candidates.visual_cache import ROOT, rows_for
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.evaluate_value import compare, predict, regress
from runners.captioning.facts.features import base, read, save

MODES = ("keep", "parallel", "first", "second")


def load(split):
    rows = rows_for(split)
    old = original_captions(split)
    rec = read(ROOT / f"{split}_candidate_captions.json")
    assert set(rec) == {n for n, t in old.items() if base.normalize(t) not in base.STABLE}
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    assert refs.keys() == old.keys()
    return rows, refs, old, rec


def metrics(ref, caps):
    h = {n: [base.normalize(caps[n])] for n in ref}
    b, _ = Bleu(4).compute_score(ref, h, verbose=0)
    r, _ = Rouge().compute_score(ref, h)
    c, each = Cider().compute_score(ref, h)
    return (
        dict(BLEU4=100 * float(b[-1]), ROUGE_L=100 * float(r), CIDEr=100 * float(c)),
        np.asarray(each) * 100,
    )


def training_rules():
    rows, ref, old, rec = load("cal")
    drafts = {}
    for a in DRAFTS:
        cs = {n: (rec[n]["drafts"][a] if n in rec else old[n]) for n in old}
        drafts[a] = metrics(ref, cs)[0]
    chosen = max(DRAFTS, key=lambda a: sum(drafts[a].values()))
    info = {n: r["edits"][r["drafts"][chosen]] for n, r in rec.items()}
    eligible = [n for n in rec if info[n]]
    assert len(eligible) > 15
    utility = []
    for mode in MODES:
        cs = old.copy()
        for n, r in rec.items():
            cs[n] = info[n]["texts"][mode] if info[n] else r["drafts"][chosen]
        _, cider = metrics(ref, cs)
        utility.append(
            {
                n: 0.02 * c + 0.55 * sum(overlap(cs[n], r) for r in ref[n]) / len(ref[n])
                for n, c in zip(ref, cider)
            }
        )
    u = np.array([[utility[k][n] - utility[0][n] for k in (1, 2, 3)] for n in eligible])
    x = np.asarray([info[n]["features"] for n in eligible])
    w = np.ones(len(x))
    fold = np.array([bucket(n, "caption-schedule-fold", 5) for n in eligible])
    oof = np.zeros_like(u)
    for k in range(5):
        tr = fold != k
        if (~tr).any():
            coef = regress(x[tr], u[tr], w[tr])
            oof[~tr] = [predict(p, coef) for p in x[~tr]]

    def trial(t):
        arm = np.argmax(oof, axis=1)
        act = np.max(oof, axis=1) > t
        return float(u[np.arange(len(x)), arm][act].sum())

    candidates = (0.0, 0.01, 0.03, 0.06, 0.12)
    benefit, threshold = max([(0.0, 1e7)] + [(trial(t), t) for t in candidates])
    return dict(
        draft=chosen,
        cal_draft_metrics=drafts,
        eligible=len(eligible),
        threshold=threshold,
        oof_gain=benefit,
        calibration_opportunities=int(np.any(u != 0, axis=1).sum()),
        model=regress(x, u, w),
        cal_size=len(rows),
    )


def report(split):
    rows, ref, old, rec = load(split)
    rule = read(ROOT / "frozen_rule.json")
    events_root = read(base.W / "events" / f"{split}_online_0.005_captions.json")
    arms = {
        "native": events_root["native"],
        "events_root": old,
        **{
            k: old.copy()
            for k in (
                *DRAFTS,
                "new_off",
                "all_parallel",
                "all_confidence",
                "parallel_matched",
                "random_matched",
                "ftg",
            )
        },
    }
    counters = Counter()
    for n, r in rec.items():
        for a in DRAFTS:
            arms[a][n] = r["drafts"][a]
        draft = r["drafts"][rule["draft"]]
        edit = r["edits"][draft]
        texts = edit["texts"] if edit else None
        mode = "keep"
        if edit:
            counters["eligible"] += 1
            gain = predict(edit["features"], rule["model"])
            if max(gain) > rule["threshold"]:
                mode = MODES[int(np.argmax(gain)) + 1]
        counters[mode] += 1
        get = lambda a: texts[a] if texts else draft
        arms["new_off"][n] = draft
        arms["all_parallel"][n] = get("parallel")
        arms["all_confidence"][n] = get("confidence")
        arms["parallel_matched"][n] = get("keep" if mode == "keep" else "parallel")
        arms["random_matched"][n] = get("random" if mode in ("first", "second") else mode)
        arms["ftg"][n] = get(mode)
    out = {}
    per = {}
    truth = np.array([r["changed"] for r in rows], bool)
    stable = lambda t: base.normalize(t) in base.STABLE
    for a, cs in arms.items():
        if a != "native":
            assert all(stable(cs[n]) == stable(t) for n, t in old.items())
        full, p = metrics(ref, cs)
        per[a] = p
        ids = {n: t for (n, t), ch in zip(ref.items(), truth) if ch}
        changed, _ = metrics(ids, cs)
        full["OA"] = 100 * float((np.array([not stable(cs[n]) for n in ref]) == truth).mean())
        full["changed_BLEU4"] = changed["BLEU4"]
        full["changed_CIDEr_full_idf"] = float(p[truth].mean())
        out[a] = full
    pairs = [
        ("new_off", "events_root"),
        ("ftg", "events_root"),
        ("ftg", "new_off"),
        ("ftg", "parallel_matched"),
        ("ftg", "random_matched"),
        ("all_confidence", "all_parallel"),
        ("grounded_consensus", "beam"),
    ]
    ix = np.random.default_rng(329).integers(len(rows), size=(2000, len(rows)))
    paired = {
        a
        + "-"
        + b: dict(
            **compare(per[a], per[b], ix),
            caption_differences=sum(
                base.normalize(arms[a][n]) != base.normalize(arms[b][n]) for n in ref
            ),
        )
        for a, b in pairs
    }
    save(
        ROOT / f"{split}_metrics.json",
        dict(n=len(rows), arms=out, paired=paired, scheduling=dict(counters)),
    )
    save(ROOT / f"{split}_captions.json", arms)
    save(ROOT / f"{split}_refs.json", ref)
    print(
        split,
        "events_root",
        out["events_root"],
        "off",
        out["new_off"],
        "ftg",
        out["ftg"],
        "schedule",
        dict(counters),
        flush=True,
    )


def main():
    files = (
        "visual_cache.py",
        "caption_model.py",
        "generate_candidates.py",
        "evaluate_candidates.py",
    )
    proto = dict(
        previous="events primary online .005, stable output frozen across all new arms",
        training="official changed training scenes; group-level internal early stopping by held-out autoregressive NLL; every training reference used each epoch; AR + masked content reconstruction + training-mask occupancy",
        calibration="654 reserved validation examples; fix draft on BLEU4+ROUGE-L+CIDEr, fit expected payoff from paired content-word choices with five-fold threshold selection",
        primary=[
            "new_off vs events_root: caption generation",
            "ftg vs new_off: overall refinement",
            "ftg vs parallel_matched and random_matched: order only",
        ],
        holdout="661 validation examples, then all 1929 previously inspected official test examples; no external replication",
        files={
            s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in files
        },
    )
    path = ROOT / "protocol.json"
    if path.exists():
        assert read(path) == proto
    save(path, proto)

    def mark(stage):
        save(ROOT / "status.json", dict(stage=stage, at=time.strftime("%F %T %z")))
        print(stage, flush=True)

    for sp in ("cal", "val", "test"):
        if sp == "test":
            assert (ROOT / "frozen_rule.json").is_file()
        if not (ROOT / "features" / (sp + ".json")).is_file():
            mark("encoding " + sp)
            subprocess.run(
                [sys.executable, "-m", "runners.captioning.candidates.visual_cache", sp], check=True
            )
        if not (ROOT / f"{sp}_candidate_captions.json").exists():
            mark("generating " + sp)
            generate(sp)
        if sp == "cal":
            if not (ROOT / "frozen_rule.json").is_file():
                mark("freezing calibration rule")
                save(ROOT / "frozen_rule.json", training_rules())
        else:
            mark("evaluating " + sp)
            report(sp)
    mark("complete")


if __name__ == "__main__":
    main()
