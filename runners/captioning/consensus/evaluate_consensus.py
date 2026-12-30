"""Evaluate nearest-neighbor consensus and local caption corrections."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from runners.captioning.candidates.caption_model import restore
from runners.captioning.candidates.evaluate_candidates import metrics
from runners.captioning.candidates.generate_candidates import (
    descriptor,
    original_captions,
    overlap,
)
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.consensus.consensus import TrainingConsensus, local_proposal
from runners.captioning.crossfit.evaluate_value import compare
from runners.captioning.facts.features import base, read, save
from runners.captioning.reranking.run_rerank import references
from runners.captioning.reranking.visual_facts import OUT as RERANK
from runners.captioning.spatial.spatial_pairs import OUT as SPATIAL
from runners.captioning.spatial.spatial_pairs import PairVerifier, infer
from utils.paths import stage

OUT = stage("consensus")
RETRIEVAL = ((8, 0.0), (8, 0.5), (32, 0.5), (8, 1.0), (32, 1.0))
THRESHOLDS = (None, 3.5, 2.2)


def mark(stage, **kw):
    save(OUT / "status.json", dict(stage=stage, time=time.strftime("%F %T %z"), **kw))
    print(stage, kw, flush=True)


def normalized_weights(s):
    w = np.exp((s - s.max()) / 0.09)
    return w / w.sum()


@torch.inference_mode()
def prepare(split, bank, descriptors, caption_model, verifier):
    raw = read(RERANK / f"{split}_pool.json")
    names, features = load_features(split)
    assert set(names).isdisjoint(bank.names)
    origin = {n: i for i, n in enumerate(names)}
    routed = list(raw)
    order = [origin[n] for n in routed]
    logits = infer(verifier, features[order]).cpu().numpy()
    near = {}
    weights = {}
    for offset in range(0, len(routed), 24):
        query = descriptor(caption_model, features[order[offset : offset + 24]])
        values, indices = (query @ descriptors.T).topk(48)
        for name, top, cosines, q in zip(
            routed[offset : offset + 24], indices.tolist(), values.tolist(), query
        ):
            record = raw[name]
            first = [bank.by_name[n] for n in record["neighbors"]]
            ids = first + [i for i in top if i not in first][:24]
            assert len(ids) == len(set(ids)) == 32
            cosine = dict(zip(top, cosines))
            missing = [i for i in first if i not in cosine]
            if missing:
                cosine.update(zip(missing, (descriptors[missing] @ q).tolist()))
            near[name] = {8: first, 32: ids}
            weights[name] = {
                8: np.array(record["weights"]),
                32: normalized_weights(np.array([cosine[i] for i in ids])),
            }
    unique = list(dict.fromkeys(t for item in raw.values() for t in item["options"]))
    lookup = {t: i for i, t in enumerate(unique)}
    vectors = bank.encode(unique)
    pos = {n: i for i, n in enumerate(routed)}
    for n, r in raw.items():
        cs = r["options"]
        beam = cs[: r["beam_count"]]
        base_v = np.asarray(r["visual"]) * 0.07
        r["base"] = np.asarray(r["retrieval"]) + base_v
        anchor = np.array(
            [
                0.22 * sum(overlap(t, u) for u in beam) / len(beam) - 0.008 * min(j, 4)
                for j, t in enumerate(cs)
            ]
        )
        ids = [lookup[t] for t in cs]
        lengths = np.array([len(t.split()) for t in cs])
        r["alt"] = {}
        for wrong, source in ((False, n), (True, r["retrieval_donor"])):
            for k in (8, 32):

                utility = bank.utilities(vectors, ids, lengths, near[source][k], weights[n][k])
                r["alt"][k, wrong] = anchor + base_v + 0.78 * utility
        r["edits"] = {
            wrong: [local_proposal(t, logits[pos[source]]) for t in cs]
            for wrong, source in ((False, n), (True, r["visual_donor"]))
        }
    return raw


def select(pool, old, rule, wrong_retrieval=False, wrong_location=False):
    k, alpha, threshold = rule
    caps = old.copy()
    actions = {}
    for n, r in pool.items():
        idx = int(np.argmax((1 - alpha) * r["base"] + alpha * r["alt"][k, wrong_retrieval]))
        initial = r["options"][idx]
        edit = r["edits"][wrong_location][idx] if threshold is not None else None
        if edit and edit["margin"] >= threshold:
            caps[n] = edit["text"]
            assert sum(i != j for i, j in zip(initial.split(), caps[n].split())) == 1 and len(
                initial.split()
            ) == len(caps[n].split())
            actions[n] = dict(original=initial, **edit)
        else:
            caps[n] = initial
    return caps, actions


def freeze(pool, old):
    ref, _ = references("cal", old)

    def trial(rule):
        cap, edits = select(pool, old, rule)
        scores, _ = metrics(ref, cap)
        return dict(
            rule=rule,
            objective=sum(scores[key] for key in ("BLEU4", "ROUGE_L", "CIDEr")) / 3.0,
            edits=len(edits),
            **scores,
        )

    first = [trial((k, a, None)) for k, a in RETRIEVAL]

    def choose(trials):
        return max(
            (t for t in trials if t["CIDEr"] >= trials[0]["CIDEr"] - 1e-8),
            key=lambda t: t["objective"],
        )

    best = choose(first)
    second = [trial((*best["rule"][:2], t)) for t in THRESHOLDS]
    return dict(
        retrieval=best["rule"],
        combined=choose(second)["rule"],
        retrieval_trials=first,
        local_trials=second,
    )


def location_audit(split, edits):
    rows = {r["name"]: r for r in rows_for(split)}
    corrected = worsened = ambiguous = 0
    for n, e in edits.items():
        mask = base.array(rows[n]["paths"][2], "RGB")[:, :, 0] == (128, 255)[e["obj"]]
        size = int(mask.sum())
        half = mask[:, : mask.shape[1] // 2] if e["axis"] == 0 else mask[: mask.shape[0] // 2]
        left_or_top = int(half.sum())
        if size < 32 or left_or_top not in (0, size):
            ambiguous += 1
            continue
        sign = -1 if left_or_top == size else 1
        if sign == e["old_sign"]:
            worsened += 1
        else:
            corrected += 1
    return dict(edited=len(edits), corrected=corrected, worsened=worsened, unresolved=ambiguous)


def evaluate(split, pool, old, rule):
    ret = rule["retrieval"]
    combined = rule["combined"]
    base_rule = (8, 0.0, None)
    plans = {
        "reranked": (base_rule, False, False),
        "new8": ((8, 0.5, None), False, False),
        "new32": ((32, 0.5, None), False, False),
        "retrieval_selected": (ret, False, False),
        "retrieval_donor": (ret, True, False),
        "local_only": ((8, 0.0, 2.2), False, False),
        "local_donor": ((8, 0.0, 2.2), False, True),
        "combined": (combined, False, False),
        "combined_donor": (combined, True, True),
    }
    preds = {}
    acted = {}
    for a, (r, wr, wl) in plans.items():
        preds[a], acted[a] = select(pool, old, r, wr, wl)
    assert preds["reranked"] == read(RERANK / f"{split}_captions.json")["visual_fixed"]

    save(OUT / f"{split}_captions.json", preds)
    save(OUT / f"{split}_edits.json", acted)
    ref, truth = references(split, old)
    assert set(ref) == set(preds["reranked"])
    scores = {}
    per = {}
    for a, cs in preds.items():
        assert all((base.normalize(cs[n]) not in base.STABLE) == (n in pool) for n in ref)
        scores[a], per[a] = metrics(ref, cs)
        scores[a]["OA"] = 100 * float((np.array([n in pool for n in ref]) == truth).mean())
    ix = np.random.default_rng(329).integers(len(ref), size=(2000, len(ref)))
    pairs = [
        (a, "reranked") for a in ("new8", "new32", "retrieval_selected", "local_only", "combined")
    ]
    pairs.extend(
        [
            ("new32", "new8"),
            ("retrieval_selected", "retrieval_donor"),
            ("local_only", "local_donor"),
            ("combined", "retrieval_selected"),
            ("combined", "combined_donor"),
        ]
    )
    diffs = {
        a
        + "-"
        + b: dict(
            **compare(per[a], per[b], ix), changed=sum(preds[a][n] != preds[b][n] for n in ref)
        )
        for a, b in pairs
    }
    save(OUT / f"{split}_refs.json", ref)
    save(
        OUT / f"{split}_metrics.json",
        dict(
            n=len(ref),
            routed=len(pool),
            arms=scores,
            paired=diffs,
            location_audit={
                a: location_audit(split, acted[a])
                for a in ("local_only", "local_donor", "combined")
            },
        ),
    )


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    inputs = [
        *Path(__file__).parent.glob("*.py"),
        SPATIAL / "pair_model.pt",
        *[RERANK / f"{s}_pool.json" for s in ("cal", "val", "test")],
    ]
    save(
        OUT / "protocol.json",
        dict(
            primary="calibration frozen combined vs RERANK fixed .07; full test, previously inspected",
            secondary="retrieval only, permuted training neighbors, local word edit only, permuted current visual evidence",
            retrieval_grid=RETRIEVAL,
            location_grid=THRESHOLDS,
            calibration="max mean BLEU4/ROUGE-L/CIDEr with CIDEr floor at baseline",
            lexical="one changed object, sentence-final explicit image side, at most one word; reference masks used only for post-hoc audit",
            hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        ),
    )
    mark("building training-only retrieval bank")
    rows = rows_for("train")
    bank = TrainingConsensus(rows)
    model, _ = restore()
    model.eval()
    names, x = load_features("train")
    assert names == bank.names
    with torch.inference_mode():
        descriptors = torch.cat([descriptor(model, b) for b in x.split(80)])
    del x
    verifier = PairVerifier(read(SPATIAL / "training.json")["dim"]).cuda().eval()
    verifier.load_state_dict(torch.load(SPATIAL / "pair_model.pt", weights_only=True))
    for split in ("cal", "val", "test"):
        mark("retrieving and scoring " + split)
        pool = prepare(split, bank, descriptors, model, verifier)
        old = original_captions(split)
        if split == "cal":
            save(OUT / "frozen.json", freeze(pool, old))
            mark("rules frozen", selected=read(OUT / "frozen.json")["combined"])
        else:
            evaluate(split, pool, old, read(OUT / "frozen.json"))
    mark("complete")


if __name__ == "__main__":
    main()
