import argparse

import numpy as np
import torch
from models.ftg import commit_mask
from runners.captioning.candidates import caption_model as cm
from runners.captioning.candidates.visual_cache import rows_for
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.evaluate_value import predict, regress
from runners.captioning.facts.features import base, read, save
from runners.captioning.gate.candidate_data import RULE_PATH, freeze_candidates
from runners.captioning.gate.train_evidence import (
    OUT,
    STABLE,
    partition,
    prepare,
    run_name,
    view,
)
from runners.captioning.ranking.ranker import evaluate
from runners.captioning.routing.scene_ftg import upper_cut
from torch.nn import functional as F


@torch.inference_mode()
def likelihoods(model, vocab, x, names, pool):
    lookup = {w: i for i, w in enumerate(vocab)}
    groups = torch.zeros((len(vocab), 3), device="cuda")
    for k, indices in enumerate(cm.groups(vocab)[:3]):
        groups[indices, k] = 1

    def tokens(text):
        ids = (
            [cm.BOS]
            + [lookup.get(w, cm.UNK) for w in base.normalize(text).split()[: cm.MAX - 2]]
            + [cm.EOS]
        )
        return ids + [cm.PAD] * (cm.MAX - len(ids))

    result = {}
    for start in range(0, len(names), 48):
        part = names[start : start + 48]
        mem = model.encode(x[start : start + len(part)])
        phrases = [pool[n]["options"] + [STABLE] for n in part]
        index = torch.arange(len(part), device="cuda").repeat_interleave(
            torch.tensor([len(a) for a in phrases], device="cuda")
        )
        text = torch.tensor([tokens(t) for ts in phrases for t in ts], device="cuda")
        pieces = []
        for subset in torch.arange(len(text), device="cuda").split(192):
            ids = text[subset]
            target = ids[:, 1:]
            logits = model.decode(mem[index[subset]], ids[:, :-1])
            lp = F.log_softmax(logits, -1).gather(-1, target[:, :, None]).squeeze(-1)
            valid = target.ne(cm.PAD)
            avg = (lp * valid).sum(-1) / valid.sum(-1)
            mask = groups[target]
            count = mask.sum(1)
            term = torch.where(
                count > 0, (lp[:, :, None] * mask).sum(1) / count.clamp_min(1), avg[:, None]
            )
            pieces.append(torch.cat([avg[:, None], term], 1).cpu().numpy())
        arrays = np.split(np.concatenate(pieces), np.cumsum([len(a) for a in phrases])[:-1])
        for n, a in zip(part, arrays):
            result[n] = a
    return result


def zscore(a):
    return (a - a.mean()) / max(0.05, a.std())


def scores(data, values):
    rows = {}
    for n, mat in values.items():
        r = data[n]
        x = mat[:-1]
        off = mat[-1, 0]
        anchor = np.array(r["anchor"])
        evidence = 0.55 * x[:, 0] + 0.2 * x[:, 1] + 0.15 * x[:, 2] + 0.10 * x[:, 3]
        rank = 0.60 * zscore(anchor) + 0.40 * zscore(evidence)
        j = int(rank.argmax())
        delta = x[j, 0] - off
        prob = np.clip(r["zoom"], 1e-5, 1 - 1e-5)
        b = np.log(prob / (1 - prob)) + 0.45 * delta
        rows[n] = dict(
            j=j,
            B=float(b),
            vector=[
                float(v)
                for v in (
                    r["p"],
                    r["zoom"],
                    off,
                    *x[j],
                    delta,
                    anchor[j],
                    evidence[j],
                    rank[j] - np.partition(rank, -2)[-2] if len(rank) > 1 else 0,
                    len(r["options"][j].split()) / 30.0,
                )
            ],
        )
    return rows


def predict_rows(split, kind, fold, model, vocab, shuffle=False):
    prepare(split)
    freeze_candidates(split)
    data = read(OUT / f"{split}_pool.json")
    image = torch.load(OUT / f"{split}_visual.pt", weights_only=True)
    loc = {n: i for i, n in enumerate(image["names"])}
    if split == "train":
        _, _, ids = partition(image["names"], fold)
        names = [image["names"][i] for i in ids]
    else:
        names = sorted(data["review"])
    source = list(names)
    if shuffle:
        source = sorted(names, key=lambda n: bucket(n, "final-proof-derangement", 2**40))
        donor = dict(zip(source, source[1:] + source[:1]))
        source = [donor[n] for n in names]
        assert all(a != b for a, b in zip(names, source))
    x = view(image, kind)[[loc[n] for n in source]].cuda()
    return data, scores(data["pool"], likelihoods(model, vocab, x, names, data["pool"]))


def fit_gate(data, scored):
    names = sorted(scored)
    x = np.asarray([scored[n]["vector"] for n in names])
    y = np.asarray([data["pool"][n]["reward"][scored[n]["j"]] for n in names])
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y < 0).any() and (y > 0).any()

    p = x[:, 0]
    return regress(x, y, 1 + 3 * p * (1 - p))


def reviewed(data, fraction):
    ordered = sorted(data["review"], key=lambda n: (abs(2 * data["pool"][n]["p"] - 1), n))
    return ordered[: int(fraction * len(ordered))]


def correct_cut(x, negative, budget):
    c = upper_cut(np.asarray(x), negative, budget)
    return -1e10 if not np.isfinite(c) else c


def calibrate(data, scored, model, truth, fraction):
    ids = reviewed(data, fraction)
    neg = np.asarray([not truth[n] for n in ids])
    original = read(RULE_PATH)["zoom_cuts"]["ftg"]
    budget = sum(data["pool"][n]["zoom"] >= original and not truth[n] for n in ids)
    values = [float(predict(scored[n]["vector"], model).item()) for n in ids]
    return dict(
        A=original,
        B=correct_cut([scored[n]["B"] for n in ids], neg, budget),
        C=max(0.0, correct_cut(values, neg, budget)),
        allowed_review_fp=budget,
    )


def arms(data, scored, model, rule, fraction):
    pool = data["pool"]
    default = data["baseline"].copy()
    for n in data["direct"]:
        default[n] = pool[n]["options"][int(np.argmax(pool[n]["anchor"]))]
    out = {k: default.copy() for k in ("A", "B", "C")}
    ids = reviewed(data, fraction)
    gain = torch.tensor(
        [float(predict(scored[n]["vector"], model).item()) - rule["C"] for n in ids],
        dtype=torch.float64,
    )
    proposed = torch.ones_like(gain, dtype=torch.bool)

    keep = commit_mask(proposed, proposed, torch.zeros_like(gain), 1.0, review_gain=gain)
    for i, n in enumerate(ids):
        r = pool[n]
        j = scored[n]["j"]
        if r["zoom"] >= rule["A"]:
            out["A"][n] = r["options"][int(np.argmax(r["anchor"]))]
        if scored[n]["B"] >= rule["B"]:
            out["B"][n] = r["options"][j]
        if not keep[i]:
            out["C"][n] = r["options"][j]
    return out


def run(kind, objective, seed, fold, split, primary=False, refs_count=5):
    folder = OUT / run_name(kind, objective, seed, fold, refs_count)
    path = folder / "frozen_gate.json"
    spec = torch.load(folder / "best.pt", weights_only=True)
    vocab = spec["vocab"]
    model = cm.Captioner(spec["dim"], len(vocab)).cuda()
    model.load_state_dict(spec["model"])
    model.eval()
    if not path.exists():
        data, scored = predict_rows("train", kind, fold, model, vocab)
        gate = fit_gate(data, scored)
        data, scored = predict_rows("cal", kind, fold, model, vocab)
        truth = {r["name"]: r["changed"] for r in rows_for("cal")}
        cuts = {str(f): calibrate(data, scored, gate, truth, f) for f in (1.0, 0.5)}
        save(path, dict(model=gate, cuts=cuts))
    rule = read(path)
    data, scored = predict_rows(split, kind, fold, model, vocab)
    results = {}
    for fraction in (1.0, 0.5) if primary else (1.0,):
        a = arms(data, scored, rule["model"], rule["cuts"][str(fraction)], fraction)
        results.update({k if fraction == 1.0 else k + "_half": v for k, v in a.items()})
    if primary:
        _, swapped = predict_rows(split, kind, fold, model, vocab, True)
        shuffled = arms(data, swapped, rule["model"], rule["cuts"]["1.0"], 1.0)
        results.update({k + "_shuffle": shuffled[k] for k in ("B", "C")})
    rows = rows_for(split)
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    truth = {r["name"]: r["changed"] for r in rows}
    results["CONSENSUS"] = data["baseline"]
    extra = [("C", "B"), ("C", "A"), ("B", "A")]
    if primary:
        extra.extend([("C", "C_shuffle"), ("C_half", "B_half")])
    evaluate(folder, split, refs, results, truth, full=primary, extra=tuple(extra))
    print(
        split,
        folder.name,
        {
            k: round(v["CIDEr"], 3)
            for k, v in read(folder / f"{split}_metrics.json")["arms"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind")
    p.add_argument("objective")
    p.add_argument("seed", type=int)
    p.add_argument("fold", type=int)
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("--primary", action="store_true")
    p.add_argument("--refs", type=int, choices=[1, 3, 5], default=5)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run(a.kind, a.objective, a.seed, a.fold, a.split, a.primary, a.refs)
