"""Learn when a fresh view is worth acquiring. Calibrate on training OOF and named calibration scenes."""

import argparse
import math

import numpy as np
from runners.captioning.crossfit.crossfit import HERE as CROSSFIT
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.evaluate_value import (
    compare,
    exact,
    per_image,
    predict,
    regress,
)
from runners.captioning.crossfit.paired import selected
from runners.captioning.events.tiles import ROOT
from runners.captioning.facts.features import base, read, save
from runners.captioning.facts.verifier import facts, target
from scipy.optimize import minimize
from scipy.special import expit

CAPS = (0.005, 0.01, 0.02)
RATE = 0.25
POLICIES = ("coarse", "repeat", "targeted", "uncertain", "random", "always_zoom")


def view(v):
    tiles = np.asarray(v["regions"])
    rank = np.sort(tiles.max(1))
    logit = lambda t: np.log(np.clip(t, 0.0001, 0.9999) / (1 - np.clip(t, 0.0001, 0.9999)))
    return [logit(v["p"]), *logit(np.asarray(v["obj"])), *logit(rank), rank[-1] - rank[-2]]


def load_data(split):
    rows = selected(split, base.v.load_rows(base.ROOT / "data"))
    original = {}
    stable = []
    by = {}
    shared = {}
    features = {}
    events = read(ROOT / f"{split}_events.json")
    for row in rows:
        n = row["name"]
        r = read(CROSSFIT / (split + "_pairs") / (n + ".json"))
        original[n] = r["original"]
        if base.normalize(r["original"]) not in base.STABLE:
            continue
        stable.append(n)
        by[n] = row
        p = r["prior"]
        shared[n] = r["choices"].get("vision_natural", f"a {p['obj']} was {p['act']}.")
        co = view(events[n]["coarse"])
        hi = view(events[n]["zoom"])
        features[n] = (co + [p["p"], p["obj_p"], p["act_p"]], hi)
    assert set(stable) <= set(events)
    return rows, original, stable, by, shared, features


def matrix(names, features):
    low = np.array([features[n][0] for n in names])
    hi = np.array([features[n][1] for n in names])
    return low, np.column_stack(
        (low, hi, hi[:, 0] - low[:, 0], hi[:, 3:7].max(1) - low[:, 3:7].max(1))
    )


def fit_logit(x, y):
    mean = x.mean(0)
    std = x.std(0).clip(0.05)
    z = np.column_stack((np.ones(len(x)), ((x - mean) / std).clip(-6, 6)))

    def loss(w):
        s = z @ w
        return (np.logaddexp(0, s) - y * s).sum() + 3 * np.sum(w[1:] ** 2), z.T @ (
            expit(s) - y
        ) + np.r_[0, 6 * w[1:]]

    fit = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(mean=mean.tolist(), std=std.tolist(), w=fit.x.tolist())


def proba(x, m):
    return expit(
        np.column_stack((np.ones(len(x)), ((x - m["mean"]) / m["std"]).clip(-6, 6))) @ m["w"]
    )


def flags(names, co, values, cut):
    count = math.floor(len(names) * RATE)

    def top(score):
        mask = np.zeros(len(names), bool)
        mask[np.argsort(-np.asarray(score), kind="stable")[:count]] = True
        return mask

    return dict(
        targeted=top(values),
        random=top([bucket(n, "zoom-random", 10**10) for n in names]),
        uncertain=top(-np.abs(co - cut)),
    )


def replay(names, co, hi, values, cut):
    masks = flags(names, co, values, cut)
    zeros = np.zeros(len(names), bool)
    masks.update(coarse=zeros, repeat=masks["targeted"], always_zoom=~zeros)
    out = {
        a: np.where(masks[a], hi, co) if a not in ("repeat", "coarse") else co.copy()
        for a in POLICIES
    }
    return out, masks


def cutoff(scores, negative, cap):

    tail = np.sort(np.asarray(scores)[negative])[::-1]
    return float(np.nextafter(tail[math.floor(len(tail) * cap)], np.inf))


def route_input(co, x):
    return np.column_stack((co, co * (1 - co), x))


def gate_values(x, m):
    return np.array([float(np.asarray(predict(row, m)).item()) for row in x])


def freeze():
    _, _, names, by, _, features = load_data("train")
    low, allx = matrix(names, features)
    y = np.array([by[n]["changed"] for n in names], float)
    folds = np.array([bucket(n, "meta-risk", 5) for n in names])
    co = np.empty(len(y))
    hi = co.copy()
    for k in range(5):
        train = folds != k
        for x, p in ((low, co), (allx, hi)):
            p[~train] = proba(x[~train], fit_logit(x[train], y[train]))

    u = ((co - y) ** 2 - (hi - y) ** 2) * np.where(y > 0, 1.0, 2.0)
    rx = route_input(co, low)
    v = np.zeros(len(y))
    for k in range(5):
        train = folds != k
        v[~train] = gate_values(rx[~train], regress(rx[train], u[train], np.ones(train.sum())))
    models = dict(
        coarse=fit_logit(low, y), zoom=fit_logit(allx, y), route=regress(rx, u, np.ones(len(y)))
    )
    cut = cutoff(co, y == 0, 0.01)
    train, _ = replay(names, co, hi, v, cut)
    _, _, cn, cb, _, cf = load_data("cal")
    cal, _ = get_scores(cn, cf, models, cut)
    neg = np.array([not cb[n]["changed"] for n in cn])
    thresholds = {
        str(b): {a: max(cutoff(train[a], y == 0, b), cutoff(cal[a], neg, b)) for a in POLICIES}
        for b in CAPS
    }
    save(
        ROOT / "frozen.json",
        dict(
            models=models,
            coarse_cut=cut,
            thresholds=thresholds,
            train_stable_outputs=len(names),
            train_missed=int(y.sum()),
            cal_stable_outputs=len(cn),
            cal_true_stable=int(neg.sum()),
            train_oof_brier_low=float(np.mean((co - y) ** 2)),
            train_oof_brier_zoom=float(np.mean((hi - y) ** 2)),
        ),
    )


def get_scores(names, features, m, cut):
    x, z = matrix(names, features)
    co = proba(x, m["coarse"])
    hi = proba(z, m["zoom"])
    return replay(names, co, hi, gate_values(route_input(co, x), m["route"]), cut)


def summarize(rows, caps, pairs):
    names = [r["name"] for r in rows]
    refs = {r["name"]: [base.normalize(s) for s in r["captions"]] for r in rows}
    changed = np.array([r["changed"] for r in rows], bool)
    truth = [target(r) if r["changed"] else None for r in rows]
    ix = np.random.default_rng(5781).integers(len(names), size=(2000, len(names)))
    stats = {}
    values = {}
    hits = {}
    presence = {}
    for a, cs in caps.items():
        assert set(cs) == set(names)
        values[a] = np.array(list(per_image(refs, cs).values()))
        st = np.array([base.normalize(cs[n]) in base.STABLE for n in names])
        hits[a] = np.array(
            [t is not None and facts(cs[n]) == ({t[0]}, {t[1]}) for n, t in zip(names, truth)]
        )
        presence[a] = changed != st
        stats[a] = dict(
            CIDEr=float(values[a].mean()),
            misses=int((changed & st).sum()),
            stable_false=int((~changed & ~st).sum()),
            fact_hits=int(hits[a].sum()),
            fact_total=sum(t is not None for t in truth),
            edited=sum(cs[n] != caps["native"][n] for n in names),
        )
    diffs = {}
    for a, b in pairs:
        info = compare(values[a], values[b], ix)
        for met, arr in (("presence", presence), ("facts", hits)):
            w = int((arr[a] & ~arr[b]).sum())
            l = int((~arr[a] & arr[b]).sum())
            info[met] = dict(w=w, l=l, p=exact(w, l))
        diffs[a + "-" + b] = info
    return dict(
        n=len(names),
        changed=int(changed.sum()),
        stable=int((~changed).sum()),
        arms=stats,
        paired=diffs,
    )


def evaluate(split):
    rows, original, names, by, shared, features = load_data(split)
    f = read(ROOT / "frozen.json")
    scores, masks = get_scores(names, features, f["models"], f["coarse_cut"])
    out = {}
    for budget in CAPS:
        k = str(budget)
        cuts = f["thresholds"][k]
        old = read(CROSSFIT / f"{split}_captions_{k}.json")["value_only"]
        caps = dict(native=original, old_value=old)
        for a in POLICIES:
            for common in (False, True):
                key = a + "_shared" if common else a
                c = cuts["targeted" if common else a]
                cs = original.copy()
                for n, z in zip(names, scores[a]):
                    if z >= c:
                        cs[n] = shared[n]
                caps[key] = cs
        assert caps["coarse"] == caps["repeat"]
        pairs = [
            ("targeted", "native"),
            ("targeted", "old_value"),
            ("targeted", "coarse"),
            ("targeted", "random"),
            ("targeted", "always_zoom"),
            ("targeted", "coarse_shared"),
            ("targeted", "random_shared"),
            ("uncertain", "targeted"),
            ("always_zoom", "native"),
        ]
        out[k] = summarize(rows, caps, pairs)
        save(ROOT / f"{split}_captions_{k}.json", caps)
    acquisition = {a: int(m.sum()) for a, m in masks.items()}
    save(
        ROOT / f"{split}_routes.json",
        {n: {a: bool(m[i]) for a, m in masks.items()} for i, n in enumerate(names)},
    )
    save(
        ROOT / f"{split}_summary.json",
        dict(
            budgets=out,
            native_stable_outputs=len(names),
            rechecked=acquisition,
            equivalent_fresh_crop_views={
                a: 4 * m for a, m in acquisition.items() if a not in ("coarse", "repeat")
            },
        ),
    )
    print(split, "primary", out["0.005"]["arms"]["targeted"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "val", "test"))
    stage = p.parse_args().stage
    if stage == "fit":
        freeze()
    else:
        evaluate(stage)
