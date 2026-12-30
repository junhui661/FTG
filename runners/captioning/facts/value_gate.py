import json

"""Fit a correction-value gate on actual calibration counterfactuals and replay on held-out captions."""
import hashlib
import pathlib
import re
from collections import Counter

import numpy as np
import torch
from runners.captioning.facts.decoders import Gate, Vocabulary, instrument, run
from runners.captioning.facts.features import OUT, base, checkpoint, read, save
from runners.captioning.facts.verifier import ACT_RX, ACTS, facts
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn import functional as F

DIR = OUT / "value_gate"
FEATURES = (
    "p",
    "pooled",
    "obj_p",
    "act_p",
    "joint_ab",
    "object_gain",
    "action_gain",
    "action_order",
    "plan_seed",
)


def ordered_views(net, pair):
    crop = net.vision(pair)
    grid = crop[:, [0, 1, 0, 0, 1, 1, 1, 0]].reshape(4, 2, *crop.shape[2:])
    z, _ = net.temporal(grid)
    z = F.adaptive_avg_pool2d(z.flatten(0, 1).permute(0, 3, 1, 2), (8, 8))
    return net.base.model.multi_modal_projector(z.flatten(2).transpose(1, 2)).reshape(4, 128, -1)


def score_claim(net, views, text, rx):
    found = list(re.finditer(rx, text.lower()))
    assert found
    tokens, spans = base.v.offsets(net.tok, text)
    at = [
        len(net.prefix) + i
        for i, (a, b) in enumerate(spans)
        if any(a < f.end() and b > f.start() for f in found)
    ]
    seq = net.prefix.tolist() + tokens + [base.v.EOS[0]]
    seq += [base.v.MASK] * (-len(seq) % base.v.BLOCK)
    ids = net.prefix.new_tensor(seq).repeat(4, 1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, at] = True
    tgt = ids[mask].clone()
    ids[mask] = base.v.MASK
    return (
        net.denoise(ids, views, mask)
        .log_softmax(-1)
        .gather(1, tgt[:, None])
        .reshape(4, -1)
        .mean(1)
        .tolist()
    )


@torch.inference_mode()
def collect(net, vocab, scope, fn, rows, split):
    folder = DIR / split
    folder.mkdir(exist_ok=True)
    preds = read(OUT / (("val" if split == "cal" else split) + "_predictions.json"))
    records = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j, row in enumerate(rows, 1):
            n = row["name"]
            path = folder / (n + ".json")
            if not path.exists():
                pred = preds[n]
                eligible = pred["p"] >= 0.25 and pred["obj_p"] >= 0.45
                pair = vis = None

                def decode(mode, prefix=None):
                    gate = Gate(mode, n, pred, True, vocab, len(net.prefix))
                    return run(net, vis, scope, fn, gate, prefix), gate

                if split == "cal":
                    pair = base.rgb(row)[None]
                    vis = net.visual_prefix(pair)[0]
                    orig, gate = decode("native")
                    early = gate.early_negative
                else:
                    prev = read(OUT / (split + "_rows") / (n + ".json"))
                    orig = prev["arms"]["A"]
                    early = prev["trace"]["native"]["early_negative"]
                rec = dict(name=n, A=orig, early=early, candidate=None, features=None)
                if eligible and (base.normalize(orig) in base.STABLE or early):
                    if pair is None:
                        pair = base.rgb(row)[None]
                        vis = net.visual_prefix(pair)[0]
                    obj, act = pred["obj"], pred["act"]
                    plan = {
                        "added": "a new " + obj,
                        "removed": "a " + obj + " was removed",
                        "expanded": "a " + obj + " was widened",
                    }[act]
                    for k, seed in enumerate(("a " + obj, plan)):
                        prefix = torch.cat(
                            (
                                net.prefix,
                                net.prefix.new_tensor(
                                    net.tok.encode(seed, add_special_tokens=False)
                                ),
                            )
                        )
                        cand, _ = decode("plain", prefix)
                        if facts(cand) != ({obj}, {act}):
                            continue
                        views = ordered_views(net, pair)
                        o = score_claim(net, views, cand, base.v.OBJECTS[obj])
                        a = score_claim(net, views, cand, ACT_RX[ACTS.index(act)])
                        vec = [
                            pred["p"],
                            pred["pooled"],
                            pred["obj_p"],
                            pred["act_p"],
                            (o[0] + a[0]) / 2,
                            o[0] - (o[1] + o[2]) / 2,
                            a[0] - (a[1] + a[2]) / 2,
                            a[0] - a[3],
                            float(k),
                        ]
                        rec.update(candidate=cand, features=vec, obj=obj, act=act)
                        break
                save(path, rec)
            records.append(read(path))
            if j % 10 == 0 or j == len(rows):
                save(DIR / "progress.json", dict(stage=split, done=j, total=len(rows)))
    return records


def utility(row, rec):
    if not row["changed"]:
        return -2
    proposed = facts(rec["candidate"])
    original = facts(rec["A"])
    matches = [facts(t) for t in row["captions"]]
    exact = lambda f: (
        sum(a == f[0] and b == f[1] for a, b in matches) if len(f[0]) == len(f[1]) == 1 else 0
    )
    if exact(proposed) >= 2 and exact(original) < 2:
        return 1
    if exact(original) >= 2 and exact(proposed) < 2:
        return -2
    if (
        max(
            Counter(
                (tuple(sorted(a)), tuple(sorted(b))) for a, b in matches if len(a) == len(b) == 1
            ).values(),
            default=0,
        )
        >= 2
        and exact(proposed) == 0
    ):
        return -1
    return 0


def fit(x, y):
    if len(x) == 0:
        return dict(
            mean=[0.0] * len(FEATURES),
            std=[1.0] * len(FEATURES),
            weights=[0.0] * (len(FEATURES) + 1),
        )
    mean = x.mean(0)
    std = x.std(0).clip(0.05)
    z = np.column_stack([np.ones(len(x)), ((x - mean) / std).clip(-5, 5)])

    def objective(w):
        s = z @ w
        return (np.logaddexp(0, s) - y * s).sum() + 2 * (w[1:] @ w[1:]) + 0.1 * w[0] ** 2, z.T @ (
            expit(s) - y
        ) + np.r_[0.2 * w[0], 4 * w[1:]]

    res = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(str(res.message))
    return dict(mean=mean.tolist(), std=std.tolist(), weights=res.x.tolist())


def prob(x, model):
    z = ((x - model["mean"]) / model["std"]).clip(-5, 5)
    w = np.array(model["weights"])
    return expit(z @ w[1:] + w[0])


def calibrate(rows, records):
    by = {r["name"]: r for r in rows}
    pairs = [r for r in records if r["candidate"] and base.normalize(r["A"]) in base.STABLE]
    x = np.array([r["features"] for r in pairs]).reshape(-1, len(FEATURES))
    u = np.array([utility(by[r["name"]], r) for r in pairs])
    y = (u > 0).astype(float)
    folds = np.array(
        [int(hashlib.sha256(("valuefold" + r["name"]).encode()).hexdigest(), 16) % 5 for r in pairs]
    )
    scores = np.zeros(len(pairs))
    for k in range(5):
        keep = folds != k
        scores[~keep] = prob(x[~keep], fit(x[keep], y[keep]))
    max_fp = 0.02 * sum(
        not by[r["name"]]["changed"] and base.normalize(r["A"]) in base.STABLE for r in records
    )
    stable = np.array([not by[r["name"]]["changed"] for r in pairs], dtype=bool)
    best = (0, 1.01)
    for t in (0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
        flag = scores >= t
        if (flag & stable).sum() <= max_fp and int(u[flag].sum()) > 0:
            best = max(best, (int(u[flag].sum()), t))
    return dict(
        model=fit(x, y),
        threshold=best[1],
        oof_utility=best[0],
        candidate_pairs=len(x),
        positive=int(y.sum()),
        weights_for_utility="support gain +1, stable harm -2, conflicting changed fact -1, ambiguous 0",
    )


def report(rows, records, rule, router):
    names = [r["name"] for r in rows]
    by = {r["name"]: r for r in rows}
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    output = {}
    scores = {}
    packet = []
    for rec in records:
        n = rec["name"]
        a = rec["A"]
        c = rec["candidate"]
        x = rec["features"]
        native_stable = base.normalize(a) in base.STABLE
        static = bool(
            c
            and x[0] > router["thresholds"]["p"]
            and x[2] >= router["min_obj_p"]
            and x[3] >= router["min_act_p"]
        )
        worth = bool(c and prob(np.array(x), rule["model"]) >= rule["threshold"])
        output[n] = dict(
            A=a,
            static_post=c if static and native_stable else a,
            static_early=c if static and rec["early"] else a,
            value_post=c if worth and native_stable else a,
            value_early=c if worth and rec["early"] else a,
        )
        opts = sorted(
            set(output[n].values()), key=lambda t: hashlib.sha256((n + t).encode()).digest()
        )
        if len(opts) > 1:
            packet.append(dict(name=n, choices=opts))
    report = {}
    for arm in ("A", "static_post", "static_early", "value_post", "value_early"):
        caps = {n: [base.normalize(output[n][arm])] for n in names}
        v, e = base.Cider().compute_score(refs, caps)
        scores[arm] = np.array(e) * 100
        diff = [r for r in records if output[r["name"]][arm] != r["A"]]
        report[arm] = dict(
            CIDEr=100 * float(v),
            template_misses=sum(by[n]["changed"] and caps[n][0] in base.STABLE for n in names),
            stable_outside_templates=sum(
                not by[n]["changed"] and caps[n][0] not in base.STABLE for n in names
            ),
            switched=len(diff),
            weak_utility=sum(utility(by[r["name"]], r) for r in diff),
        )
    rng = np.random.default_rng(142)
    ix = rng.integers(0, len(names), size=(2000, len(names)))
    paired = {}
    for arm, other in (
        ("value_early", "A"),
        ("value_early", "value_post"),
        ("value_post", "static_post"),
        ("value_early", "static_early"),
    ):
        d = scores[arm] - scores[other]
        paired[arm + "-" + other] = dict(
            delta=float(d.mean()),
            CI95_fixed_idf=np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist(),
        )
    return dict(n=len(rows), arms=report, paired=paired), packet, output


def main():
    DIR.mkdir(exist_ok=True)
    proto = dict(
        script=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        main_protocol=hashlib.sha256((OUT / "router.json").read_bytes()).hexdigest(),
        plan="fit on 654 calibration scenes only; candidate generation, visual critiques and candidate set are identical for all four policies; one freeze then validation and test",
        features=FEATURES,
        positive_reference_votes=2,
        abstain_if_no_calibration_gain=True,
    )
    file = DIR / "protocol.json"
    if file.exists():
        assert read(file) == json.loads(json.dumps(proto))
    save(file, proto)

    allrows = base.v.load_rows(base.ROOT / "data")
    net = checkpoint()
    vocab = Vocabulary(net)
    scope, fn = instrument()
    cal = [r for r in allrows["val"] if base.calibration(r["name"])]
    valnames = set(read(base.W / "evidence/protocol.json")["main_ids"])
    assert not valnames.intersection(r["name"] for r in cal)
    records = collect(net, vocab, scope, fn, cal, "cal")
    rule = calibrate(cal, records)
    save(DIR / "frozen_rule.json", rule)
    router = read(OUT / "router.json")
    for split, rows in (
        ("val", [r for r in allrows["val"] if r["name"] in valnames]),
        ("test", allrows["test"]),
    ):
        records = collect(net, vocab, scope, fn, rows, split)
        result, packet, output = report(rows, records, rule, router)
        save(DIR / (split + "_summary.json"), result)
        save(DIR / (split + "_blinded.json"), packet)
        save(DIR / (split + "_captions.json"), output)
    save(DIR / "progress.json", dict(stage="complete"))


if __name__ == "__main__":
    main()
