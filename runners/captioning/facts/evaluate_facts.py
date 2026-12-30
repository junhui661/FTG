import argparse
import hashlib
import time
from collections import Counter

import numpy as np
import torch
from runners.captioning.facts.decoders import Vocabulary, decode_row, instrument
from runners.captioning.facts.features import OUT, base, checkpoint, read, save
from runners.captioning.facts.verifier import facts, target
from scipy.stats import binomtest

ARMS = ("A", "J", "R", "biased", "guided", "Ppool", "Pobj", "Eobj", "Pplan", "Eplan")
COMPARE = (
    ("J", "A"),
    ("J", "R"),
    ("biased", "A"),
    ("guided", "biased"),
    ("guided", "A"),
    ("Pplan", "A"),
    ("Eplan", "A"),
    ("Eplan", "Pplan"),
    ("Eobj", "Pobj"),
    ("Pplan", "Ppool"),
)


def fixed(folder):
    return hashlib.sha256((OUT / folder).read_bytes()).hexdigest()


def select(split, rows):
    if split == "val":
        names = set(read(base.W / "evidence/protocol.json")["main_ids"])
        rows = [r for r in rows if r["name"] in names]
    return sorted(rows, key=lambda r: hashlib.sha256(("fact-eval|" + r["name"]).encode()).digest())


@torch.inference_mode()
def worker(split, index, count):
    rows = select(split, base.v.load_rows(base.ROOT / "data")[split])[index::count]
    folder = OUT / (split + "_rows")
    folder.mkdir(exist_ok=True)
    preds = read(OUT / (split + "_predictions.json"))
    router = read(OUT / "router.json")
    net = checkpoint()
    scope, fn = instrument()
    vocab = Vocabulary(net)
    started = time.monotonic()
    fresh = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, row in enumerate(rows, 1):
            p = folder / (row["name"] + ".json")
            if p.exists():
                record = read(p)
                assert record["name"] == row["name"] and set(record["arms"]) == set(ARMS)
            else:
                record = decode_row(net, row, preds[row["name"]], router, vocab, scope, fn)
                assert set(record["arms"]) == set(ARMS)
                save(p, record)
                fresh += 1
            save(
                OUT / f"{split}_worker{index}.json",
                dict(
                    done=i,
                    total=len(rows),
                    new=fresh,
                    seconds_per_pair=(time.monotonic() - started) / fresh if fresh else None,
                ),
            )


def stats(rows, records):
    names = [r["name"] for r in rows]
    n = len(names)
    refs = {r["name"]: [base.normalize(s) for s in r["captions"]] for r in rows}
    changed = np.array([r["changed"] for r in rows], bool)
    labels = [target(r) for r in rows]
    subset = np.array([t is not None and r["changed"] for t, r in zip(labels, rows)], bool)
    out = {}
    per = {}
    presence = {}
    for arm in ARMS:
        values = [base.normalize(records[name]["arms"][arm]) for name in names]
        hyp = {name: [text] for name, text in zip(names, values)}
        metric, each = base.Cider().compute_score(refs, hyp)
        per[arm] = np.array(each) * 100
        assert abs(per[arm].mean() - 100 * metric) < 1e-6
        stable = np.array([s in base.STABLE for s in values])
        presence[arm] = changed != stable
        correct = sum(
            facts(text) == ({t[0]}, {t[1]}) for text, t, use in zip(values, labels, subset) if use
        )
        out[arm] = dict(
            CIDEr=float(metric * 100),
            template_misses=int(sum(changed & stable)),
            stable_outside_template=int(sum(~changed & ~stable)),
            object_action_hits=int(correct),
            scored_object_action=int(subset.sum()),
            captions_changed=sum(
                text != base.normalize(records[name]["arms"]["A"])
                for name, text in zip(names, values)
            ),
        )
    rng = np.random.default_rng(1401)
    indices = rng.integers(0, n, size=(2000, n))
    diffs = {}
    for arm, other in COMPARE:
        d = per[arm] - per[other]
        diff = presence[arm].astype(int) - presence[other].astype(int)
        w, l = int(sum(diff > 0)), int(sum(diff < 0))
        diffs[f"{arm}-{other}"] = dict(
            delta_CIDEr=float(d.mean()),
            CI95_fixed_idf=np.quantile(d[indices].mean(1), [0.025, 0.975]).tolist(),
            presence_wins=w,
            presence_losses=l,
            paired_presence_p=float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0,
        )
    return dict(
        n=n, changed=int(changed.sum()), stable=int((~changed).sum()), arms=out, paired=diffs
    )


def report(split):
    rows = select(split, base.v.load_rows(base.ROOT / "data")[split])
    records = {r["name"]: read(OUT / (split + "_rows") / (r["name"] + ".json")) for r in rows}
    out = stats(rows, records)
    audit = Counter()
    for r in records.values():
        audit["spatial_eligible"] += r["eligible"]
        audit["early_negative"] += r["trace"]["native"]["early_negative"]
        for branch in ("joint", "random", "guided", "bias"):
            t = r["trace"].get(branch, {})
            audit[branch + "_two_held"] += bool(t.get("held") and len(t["held"]["positions"]) == 2)
            audit[branch + "_logits_changed"] += bool(t.get("bias_steps"))
    out["behavior"] = dict(audit)
    save(OUT / (split + "_summary.json"), out)
    if split == "test":
        seen = set(read(base.W / "calibration/protocol.json")["test"])
        save(
            OUT / "test_excluding_previous_256.json",
            stats([r for r in rows if r["name"] not in seen], records),
        )
    packet = []
    key = []
    for name, r in records.items():
        options = sorted(
            set(r["arms"].values()), key=lambda t: hashlib.sha256((name + t).encode()).digest()
        )
        if len(options) > 1:
            packet.append(dict(name=name, choices=options))
            key.append(dict(name=name, arms={k: options.index(t) for k, t in r["arms"].items()}))
    save(OUT / (split + "_blind_changes.json"), packet)
    save(OUT / (split + "_blind_key.json"), key)
    print(split, out["arms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["val", "test"])
    args = parser.parse_args()
    worker(args.split, 0, 1)
    report(args.split)
