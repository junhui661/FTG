import argparse
import hashlib
import math
from collections import Counter

import numpy as np
from runners.captioning.crossfit.crossfit import HERE, bucket
from runners.captioning.crossfit.paired import selected
from runners.captioning.facts.features import base, read, save
from runners.captioning.facts.verifier import facts, target
from scipy.stats import binomtest

BUDGETS = (0.0, 0.005, 0.01, 0.02)
MATCHED = (
    "parallel",
    "object_first",
    "action_first",
    "random",
    "timed",
    "learned_order",
    "random_matched",
)
ARMS = ("A", "visual_only", "value_only", *MATCHED, "learned_style")
GATES = ("visual", "value", "matched", "style")


def load(split):
    data = base.v.load_rows(base.ROOT / "data")
    rows = selected(split, data)
    records = {r["name"]: read(HERE / (split + "_pairs") / (r["name"] + ".json")) for r in rows}
    assert len(records) == len(rows) and all(n == r["name"] for n, r in records.items())
    return rows, records


def per_image(refs, hypotheses):
    caps = {n: [base.normalize(t)] for n, t in hypotheses.items()}
    avg, each = base.Cider().compute_score(refs, caps)
    scores = np.asarray(each) * 100
    assert abs(scores.mean() - 100 * avg) < 1e-5
    return dict(zip(refs, scores.tolist()))


def labels(rows, records):
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    originals = {n: r["original"] for n, r in records.items()}
    orig_score = per_image(refs, originals)
    candidates = {n: sorted(r["candidates"]) for n, r in records.items()}
    gains = {n: {} for n in records}
    for k in range(max(map(len, candidates.values()), default=0)):
        caps = {n: cs[k] if k < len(cs) else originals[n] for n, cs in candidates.items()}
        values = per_image(refs, caps)
        for n, cs in candidates.items():
            if k < len(cs):
                gains[n][cs[k]] = values[n] - orig_score[n]
    by = {r["name"]: r for r in rows}
    result = {}
    for n, r in records.items():
        row = by[n]
        votes = Counter()
        for caption in row["captions"]:
            o, a = facts(caption)
            if len(o) == 1 and len(a) == 1:
                votes[next(iter(o)), next(iter(a))] += 1
        result[n] = {}
        for text, c in r["candidates"].items():
            support = votes[c["obj"], c["act"]]
            if not row["changed"]:
                fact = -2.0
            elif support >= 2:
                fact = 1.0
            elif support == 0 and max(votes.values(), default=0) >= 2:
                fact = -1.0
            else:
                fact = 0.0
            result[n][text] = (fact, gains[n][text])
    return result


def regress(x, y, weight):
    x, y, w = map(lambda a: np.asarray(a, dtype=float), (x, y, weight))
    mu = np.average(x, axis=0, weights=w)
    sd = np.maximum(0.05, np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)))
    z = np.column_stack([np.ones(len(x)), ((x - mu) / sd).clip(-5, 5)])
    reg = np.eye(z.shape[1]) * 16
    reg[0, 0] = 0.01
    b = np.linalg.solve(z.T @ (z * w[:, None]) + reg, (z * w[:, None]).T @ y)
    return dict(mean=mu.tolist(), std=sd.tolist(), coef=b.tolist())


def predict(x, model):
    z = ((np.array(x) - model["mean"]) / model["std"]).clip(-5, 5)
    return np.r_[1.0, z] @ np.asarray(model["coef"])


def combined(y):
    return y[0] + 0.35 * np.clip(y[1] / 50.0, -2.0, 2.0)


def precommit(rec):
    p = rec["prior"]
    return [p["p"], *p["objects"], *p["actions"][0], *p["actions"][1], *rec["entropy"]]


def fit(records, outcomes):
    x, y, w = [], [], []
    before, effect = [], []
    for n, r in records.items():
        if not r["choices"]:
            continue
        for t, c in r["candidates"].items():
            x.append(c["x"])
            y.append(outcomes[n][t])
            w.append(1 / len(r["candidates"]))
        c = r["choices"]
        gains = [
            combined(outcomes[n][c[m + "_natural"]])
            for m in ("parallel", "object_first", "action_first")
        ]
        before.append(precommit(r))
        effect.append([k - gains[0] for k in gains[1:]])
    return dict(value=regress(x, y, w), order=regress(before, effect, [1.0] * len(effect)))


def options(rec, model):
    if not rec["choices"]:
        return {}, {}
    choices = rec["choices"]
    score = {
        t: float(combined(predict(c["x"], model["value"]))) for t, c in rec["candidates"].items()
    }
    values = predict(precommit(rec), model["order"])

    mode = ("parallel", "object_first", "action_first")[int(np.argmax([0.0, *values]))]
    texts = {
        m: choices[m + "_natural"] for m in MATCHED if m not in ("learned_order", "random_matched")
    }
    texts["learned_order"] = choices[mode + "_natural"]
    texts["random_matched"] = choices[("parallel" if mode == "parallel" else "random") + "_natural"]
    texts["learned_style"] = max(
        (choices[mode + "_natural"], choices[mode + "_concise"]), key=score.__getitem__
    )
    texts["visual_only"] = texts["value_only"] = choices["vision_natural"]
    p = rec["prior"]
    scores = dict(
        visual=p["p"] * p["obj_p"] * p["act_p"],
        value=score[texts["value_only"]],
        matched=score[texts["parallel"]],
        style=score[texts["learned_style"]],
    )
    return texts, scores


def representatives():
    return dict(visual="visual_only", value="value_only", matched="parallel", style="learned_style")


def calibrate(rows, records, outcome, model):
    mapping = {r["name"]: r for r in rows}
    opts = {n: options(r, model) for n, r in records.items() if r["choices"]}
    n_stable = sum(not r["changed"] for r in rows)
    rules = {}
    for limit in BUDGETS:
        budget = math.floor(n_stable * limit)
        rules[str(limit)] = {}
        for gate, arm in representatives().items():
            stats = [
                (s[gate], not mapping[n]["changed"], *outcome[n][texts[arm]])
                for n, (texts, s) in opts.items()
            ]
            best = (0.0, 0.0, 0, 1e8)
            for threshold in sorted({v[0] for v in stats}):
                passed = [v for v in stats if v[0] >= threshold]
                fp = sum(v[1] for v in passed)
                if fp > budget:
                    continue

                best = max(
                    best, (sum(v[2] for v in passed), sum(v[3] for v in passed), -fp, threshold)
                )
            rules[str(limit)][gate] = dict(
                threshold=best[3], weak_utility=best[0], additional_fp=-best[2], max_fp=budget
            )
    return rules


def freeze():
    rows, records = load("train")
    outcome = labels(rows, records)
    names = [n for n, r in records.items() if r["choices"]]
    assert len(names) > 20
    oof = []
    for k in range(5):
        fit_names = [n for n in names if bucket(n, "utility-fold", 5) != k]
        model = fit({n: records[n] for n in fit_names}, outcome)
        for n in names:
            if bucket(n, "utility-fold", 5) != k:
                continue
            texts, scores = options(records[n], model)
            oof.append(
                dict(
                    name=n,
                    score=scores["matched"],
                    actual=outcome[n][texts["parallel"]],
                    actual_timed=outcome[n][texts["timed"]],
                    actual_learned=outcome[n][texts["learned_order"]],
                )
            )
    save(HERE / "train_oof_values.json", oof)
    model = fit(records, outcome)
    cal, crecs = load("cal")
    assert not set(records).intersection(crecs)
    quotas = calibrate(cal, crecs, labels(cal, crecs), model)
    y = [v for rec in outcome.values() for v in rec.values()]
    save(
        HERE / "frozen_value.json",
        dict(
            model=model,
            rules=quotas,
            train_scenes=len(records),
            candidate_scenes=len(names),
            candidate_pairs=len(y),
            stable_candidate_scenes=sum(
                not r["changed"] and bool(records[r["name"]]["choices"]) for r in rows
            ),
            positive_pairs=sum(v[0] > 0 for v in y),
            negative_pairs=sum(v[0] < 0 for v in y),
            cal_scenes=len(cal),
            calibration_candidates=sum(bool(r["choices"]) for r in crecs.values()),
            protocol_sha256=hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
        ),
    )


def compare(a, b, indices):
    gap = a - b
    return dict(
        delta=float(gap.mean()),
        CI95_fixed_idf=np.quantile(gap[indices].mean(1), [0.025, 0.975]).tolist(),
    )


def exact(w, l):
    return float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0


def report(split):
    rows, records = load(split)
    frozen = read(HERE / "frozen_value.json")
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    names = list(refs)
    change = np.array([r["changed"] for r in rows], bool)
    truth = [target(r) if r["changed"] else None for r in rows]
    valid = np.array([v is not None for v in truth])
    choices = {n: options(r, frozen["model"]) for n, r in records.items()}
    indices = np.random.default_rng(2629).integers(len(names), size=(2000, len(names)))
    out = {}
    for cap, rule in frozen["rules"].items():
        captions = {a: {} for a in ARMS}
        for n, r in records.items():
            texts, scores = choices[n]
            for arm in ARMS:
                gate = {
                    "visual_only": "visual",
                    "value_only": "value",
                    "learned_style": "style",
                }.get(arm, "matched")
                switch = arm != "A" and bool(texts) and scores[gate] >= rule[gate]["threshold"]
                captions[arm][n] = texts[arm] if switch else r["original"]
        metrics, values, hits, presence = {}, {}, {}, {}
        for arm, cs in captions.items():
            scores = per_image(refs, cs)
            values[arm] = np.array([scores[n] for n in names])
            stable = np.array([base.normalize(cs[n]) in base.STABLE for n in names])
            hits[arm] = np.array(
                [t is not None and facts(cs[n]) == ({t[0]}, {t[1]}) for n, t in zip(names, truth)]
            )
            presence[arm] = stable != change
            metrics[arm] = dict(
                CIDEr=float(values[arm].mean()),
                misses=int((stable & change).sum()),
                stable_false=int((~stable & ~change).sum()),
                fact_hits=int(hits[arm].sum()),
                fact_total=int(valid.sum()),
                switched=sum(cs[n] != records[n]["original"] for n in names),
            )
        comparisons = {}
        pairs = [(a, "A") for a in ARMS[1:]] + [
            ("timed", "parallel"),
            ("timed", "random"),
            ("learned_order", "parallel"),
            ("learned_order", "random_matched"),
            ("value_only", "visual_only"),
            ("learned_style", "learned_order"),
        ]
        for arm, other in pairs:
            diff = compare(values[arm], values[other], indices)
            for label, arr in (("presence", presence), ("facts", hits)):
                w = int((arr[arm] & ~arr[other]).sum())
                l = int((~arr[arm] & arr[other]).sum())
                diff[label] = dict(w=w, l=l, p=exact(w, l))
            diff["different_captions"] = sum(captions[arm][n] != captions[other][n] for n in names)
            comparisons[arm + "-" + other] = diff
        out[cap] = dict(arms=metrics, paired=comparisons)
        save(HERE / (split + "_captions_" + cap + ".json"), captions)
    save(
        HERE / (split + "_summary.json"),
        dict(n=len(names), changed=int(change.sum()), stable=int((~change).sum()), budgets=out),
    )
    print(split, "primary 0.5%", out["0.005"]["arms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "val", "test"))
    a = parser.parse_args()
    if a.stage == "fit":
        freeze()
    else:
        report(a.stage)
