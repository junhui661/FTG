"""Evaluation pools and out-of-fold training candidates."""

import hashlib
import io
import math
import os
import time

import numpy as np
import torch
from PIL import Image
from runners.captioning.candidates import caption_model as cm
from runners.captioning.candidates.generate_candidates import beam, descriptor, overlap
from runners.captioning.candidates.visual_cache import extract, load_features, rows_for
from runners.captioning.consensus.consensus import TrainingConsensus
from runners.captioning.facts.features import base, checkpoint, read, save, torch_save
from runners.captioning.reranking.run_rerank import ar_scores, retrieval
from runners.captioning.reranking.visual_facts import OUT as RERANK
from runners.captioning.reranking.visual_facts import evidence, fact_score
from utils.paths import stage

OUT = stage("ranking")
CONSENSUS = base.W / "consensus"
CANDIDATES = base.W / "candidates"
DAY = OUT / "runs"


def h(name, salt):
    return int.from_bytes(hashlib.sha256((str(salt) + "|" + name).encode()).digest()[:8], "big")


def mark(folder, stage, **fields):
    data = dict(at=time.strftime("%F %T %z"), stage=stage, **fields)
    save(folder / "progress.json", data)
    print(data, flush=True)


def features_of(rows, raw):
    bank = TrainingConsensus(rows)
    unique = list(dict.fromkeys(t for r in raw.values() for t in r["options"]))
    ids = {t: i for i, t in enumerate(unique)}
    vectors = bank.encode(unique)
    result = {}
    for n, r in raw.items():
        opts = r["options"]
        k = r["beam_count"]
        neighbors = [bank.by_name[t] for t in r["neighbors"]]
        assert n not in r["neighbors"]
        w = np.asarray(r["weights"])
        util = bank.utilities(
            vectors, [ids[t] for t in opts], np.array([len(t.split()) for t in opts]), neighbors, w
        )
        feature = []
        for j, t in enumerate(opts):
            anchor = sum(overlap(t, u) for u in opts[:k]) / k
            visual = r["visual"][j]
            basic = r["retrieval"][j] + 0.07 * visual
            tf = 0.22 * anchor - 0.008 * min(j, 4) + 0.78 * util[j] + 0.07 * visual
            feature.append(
                [
                    0.5 * (basic + tf),
                    r["ar"][j],
                    r["retrieval"][j],
                    float(util[j]),
                    visual,
                    anchor,
                    min(j, 4) / 4.0,
                    len(t.split()) / 30.0,
                    float(j >= k),
                    float(w.max()),
                    float(np.std(util)),
                ]
            )
        result[n] = dict(options=opts, x=feature)
    return result


@torch.inference_mode()
def make_raw(model, vocab, rows, db_x, names, x, old):
    train_names = [r["name"] for r in rows]
    assert set(names).isdisjoint(train_names)
    desc = torch.cat([descriptor(model, p) for p in db_x.split(80)])
    images = evidence(x)
    votes = read(RERANK / "training.json")["direction_votes"]
    lookup = {t: i for i, t in enumerate(vocab)}
    out = {}
    for offset in range(0, len(names), 24):
        sub = x[offset : offset + 24]
        mem = model.encode(sub)
        beams = beam(model, mem, vocab)
        opts = []
        counts = []
        for n, texts in zip(names[offset:], beams):
            texts = [t for t in texts if t and t not in base.STABLE]
            fallback = base.normalize(old.get(n, ""))
            if not texts:
                texts = [
                    (
                        fallback
                        if fallback and fallback not in base.STABLE
                        else "a building has changed"
                    )
                ]
            counts.append(len(texts))
            opts.append(
                list(
                    dict.fromkeys(
                        texts + ([fallback] if fallback and fallback not in base.STABLE else [])
                    )
                )
            )
        ar = ar_scores(model, mem, opts, lookup)
        sims, near = (descriptor(model, sub) @ desc.T).topk(8)
        weights = (sims / 0.09).softmax(1).tolist()
        for b, (cs, js, w) in enumerate(zip(opts, near.tolist(), weights)):
            n = names[offset + b]
            refs = [rows[j]["captions"] for j in js]
            out[n] = dict(
                options=cs,
                beam_count=counts[b],
                ar=ar[b],
                neighbors=[train_names[j] for j in js],
                weights=w,
                retrieval=retrieval(cs, cs[: counts[b]], refs, w),
                visual=[fact_score(t, images[offset + b], votes) for t in cs],
            )
    return out


def train_fold(rows, x, masks, fit, dev, seed, refs, folder, fold):
    torch.manual_seed(seed)
    vocab = cm.get_vocab([rows[i] for i in fit])
    seq = cm.tokenize(rows, vocab)
    model = cm.Captioner(x.shape[-1], len(vocab)).cuda()
    content = torch.zeros(len(vocab), dtype=torch.bool, device="cuda")
    for g in cm.groups(vocab):
        content[g] = True
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.02)
    fit_idx = torch.tensor(fit, device="cuda")
    dev_idx = torch.tensor(dev, device="cuda")

    ref_order = torch.rand((len(fit), 5), device="cuda").argsort(1)[:, :refs]
    units = (fit_idx[:, None] * 5 + ref_order).flatten()
    best = math.inf
    best_ep = 0
    path = folder / f"fold{fold}_checkpoint.pt"
    start = time.monotonic()
    for ep in range(1, 19):
        model.train()
        for ids in units[torch.randperm(len(units), device="cuda")].split(96):
            i = ids // 5
            loss = cm.loss(model, x[i], seq[i, ids % 5], masks[i], content)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = float(cm.validation(model, x, seq, dev_idx))
        if not math.isfinite(v):
            raise ValueError("nonfinite held-out loss")
        if v < best - 0.002:
            best, best_ep = v, ep
            torch_save(path, model.state_dict())
        mark(
            folder,
            "training out-of-fold generator",
            fold=fold,
            epoch=ep,
            inner_nll=v,
            elapsed_epoch_mean=(time.monotonic() - start) / ep,
        )
        if ep - best_ep >= 4:
            break
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model, vocab, path, dict(best=best, epochs=ep, seconds=time.monotonic() - start)


def oof(seed, refs, folder):
    rows = rows_for("train")
    names, x = load_features("train")
    assert names == [r["name"] for r in rows]
    masks = cm.prepare_masks(rows)
    assignment = np.array([h(n, seed) % 5 for n in names])
    native = {n: read(base.W / "crossfit/train_pairs" / (n + ".json"))["original"] for n in names}
    complete = {}
    for f in range(5):
        if os.environ.get("FTG_STOP_AT") and time.time() >= float(os.environ["FTG_STOP_AT"]):
            raise SystemExit(75)
        dest = folder / f"fold{f}.json"
        if not dest.exists():
            ids = np.where(assignment != f)[0].tolist()
            held = np.where(assignment == f)[0].tolist()
            dev = [i for i in ids if h(names[i], seed + 7919) % 17 == 0]
            reject = set(dev)
            fit = [i for i in ids if i not in reject]
            model, vocab, path, training = train_fold(
                rows, x, masks, fit, dev, seed * 11 + f, refs, folder, f
            )
            mark(folder, "decoding unseen fold", fold=f, held=len(held))

            subrows = [rows[i] for i in ids]
            raw = make_raw(model, vocab, subrows, x[ids], [names[i] for i in held], x[held], native)
            data = features_of(subrows, raw)
            save(
                dest, dict(data=data, training=training, held=len(held), fit=len(fit), dev=len(dev))
            )
            del model
            path.unlink(missing_ok=True)
        fold_data = read(dest)["data"]
        assert not (complete.keys() & fold_data.keys())
        complete.update(fold_data)
    assert set(complete) == set(names)
    return complete


def prepare_common():
    rows = rows_for("train")
    for s in ("cal", "val", "test"):
        p = OUT / f"{s}_pool.json"
        if not p.exists():
            data = features_of(rows, read(RERANK / f"{s}_pool.json"))
            save(p, data)
        if s != "cal":
            prev = read(CONSENSUS / f"{s}_captions.json")["combined"]
            assert all(
                prev[n] == d["options"][np.argmax(np.asarray(d["x"])[:, 0])]
                for n, d in read(p).items()
            )


def external():
    import pyarrow as pa

    path = OUT / "dubai.arrow"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "8ad99b0af2ac3ad08f95d342c877b998bd5467e75bdcdf6502ac61a1ba4ad4c6"
    )
    table = pa.ipc.open_stream(str(path)).read_all()
    assert table.num_rows == 150
    records = table.to_pylist()
    net = checkpoint()
    images = []
    names = []
    refs = {}
    for i, r in enumerate(records):
        n = f"dubai_{i:03d}"
        names.append(n)
        pair = [
            np.asarray(
                Image.open(io.BytesIO(r[k]["bytes"]))
                .convert("RGB")
                .resize((256, 256), Image.Resampling.BILINEAR)
            )
            for k in ("jpg_A", "jpg_B")
        ]
        images.append(torch.from_numpy(np.stack(pair)).permute(0, 3, 1, 2))
        refs[n] = [base.normalize(r[f"groundtruth{j}"]) for j in range(5)]
        assert all(refs[n])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        encoded = torch.cat([extract(net, b) for b in torch.stack(images).split(12)]).cuda()
    del net
    model, vocab = cm.restore()
    rows = rows_for("train")
    train, x = load_features("train")
    assert train == [r["name"] for r in rows]
    raw = make_raw(model, vocab, rows, x, names, encoded, {})
    save(OUT / "dubai_pool.json", features_of(rows, raw))
    save(OUT / "dubai_refs.json", refs)
    torch_save(OUT / "dubai_features.pt", dict(names=names, x=encoded.cpu()))
