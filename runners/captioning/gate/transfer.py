"""Fully reviewed Dubai-CC transfer. No LEVIR-specific captioner's no-change prior is needed."""

import hashlib
import io
import math

import numpy as np
import torch
from PIL import Image
from runners.captioning.candidates import caption_model as cm
from runners.captioning.candidates.visual_cache import rows_for
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.evaluate_value import predict
from runners.captioning.events.local_head import FOLDS, EventHead
from runners.captioning.events.tiles import BOXES, EDGE
from runners.captioning.events.tiles import ROOT as EVENTS
from runners.captioning.events.tiles import pooled_global
from runners.captioning.facts.features import checkpoint, encode, read, save
from runners.captioning.gate.candidate_data import compact
from runners.captioning.gate.evaluate_gate import (
    arms,
    correct_cut,
    fit_gate,
    likelihoods,
    predict_rows,
    scores,
)
from runners.captioning.gate.train_evidence import OUT, STABLE, run_name, spatial_grid
from runners.captioning.ranking.candidate_pool import OUT as RANKING
from runners.captioning.ranking.ranker import evaluate


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def replace_source_priors(split, data, scored):
    events = read(EVENTS / f"{split}_events.json")
    for n, row in scored.items():
        p = events[n]["coarse"]["p"]
        z = events[n]["zoom"]["p"]
        row["B"] = float(row["B"] - logit(row["vector"][1]) + logit(z))
        row["vector"][:2] = [p, z]
        data["pool"][n].update(p=p, zoom=z)


@torch.inference_mode()
def external_pixels(names):
    import pyarrow as pa

    path = RANKING / "dubai.arrow"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "8ad99b0af2ac3ad08f95d342c877b998bd5467e75bdcdf6502ac61a1ba4ad4c6"
    )
    rows = pa.ipc.open_stream(str(path)).read_all().to_pylist()
    assert names == [f"dubai_{i:03d}" for i in range(len(rows))]
    net = checkpoint()
    heads = {}
    for kind in ("coarse", "zoom"):
        heads[kind] = []
        for k in range(FOLDS):
            m = EventHead().cuda().eval()
            m.load_state_dict(torch.load(EVENTS / f"{kind}_{k}.pt", weights_only=True))
            heads[kind].append(m)
    grids = []
    co = []
    hi = []
    for start in range(0, len(names), 8):
        batch = []
        for row in rows[start : start + 8]:
            pair = [
                np.asarray(
                    Image.open(io.BytesIO(row[k]["bytes"]))
                    .convert("RGB")
                    .resize((256, 256), Image.Resampling.BILINEAR)
                )
                for k in ("jpg_A", "jpg_B")
            ]
            batch.append(torch.from_numpy(np.stack(pair)).permute(0, 3, 1, 2))
        batch = torch.stack(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = encode(net, batch).cuda()
            crops = torch.stack(
                [batch[:, :, :, y : y + EDGE, x : x + EDGE] for y, x in BOXES], 1
            ).flatten(0, 1)
            hr = torch.cat([encode(net, t) for t in crops.split(16)]).cuda()
        hr = hr.reshape(len(batch), 4, *hr.shape[1:])
        low = pooled_global(raw)
        grids.append(spatial_grid(hr))
        for kind, z, out in (("zoom", hr, hi), ("coarse", low, co)):
            prob = torch.stack([m(z)[0][:, 0].sigmoid() for m in heads[kind]])
            out.extend(
                prob[
                    [
                        bucket(n, "fresh-event-fold", FOLDS)
                        for n in names[start : start + len(batch)]
                    ],
                    torch.arange(len(batch)),
                ].tolist()
            )
    return torch.cat(grids), co, hi


def run():
    folder = OUT / run_name("zoom", "caption", 1987, 0)
    spec = torch.load(folder / "best.pt", weights_only=True)
    vocab = spec["vocab"]
    model = cm.Captioner(spec["dim"], len(vocab)).cuda().eval()
    model.load_state_dict(spec["model"])
    data, tr = predict_rows("train", "zoom", 0, model, vocab)
    replace_source_priors("train", data, tr)
    gate = fit_gate(data, tr)
    data, ca = predict_rows("cal", "zoom", 0, model, vocab)
    replace_source_priors("cal", data, ca)
    truth = {r["name"]: r["changed"] for r in rows_for("cal")}
    ids = sorted(ca)
    neg = np.array([not truth[n] for n in ids])
    k = math.floor(0.02 * neg.sum())
    rule = dict(
        A=correct_cut([data["pool"][n]["zoom"] for n in ids], neg, k),
        B=correct_cut([ca[n]["B"] for n in ids], neg, k),
        C=max(
            0.0, correct_cut([float(predict(ca[n]["vector"], gate).item()) for n in ids], neg, k)
        ),
    )
    save(
        folder / "transfer_frozen.json",
        dict(
            model=gate,
            cuts=rule,
            source_calibration_scenes=len(ids),
            allowed_source_calibration_fp=k,
            mode="fully reviewed external pairs, no source captioner prior",
        ),
    )
    pool = compact(read(RANKING / "dubai_pool.json"))
    names = sorted(pool)
    x, co, hi = external_pixels(names)
    for n, p, z in zip(names, co, hi):
        pool[n].update(p=p, zoom=z)
    frozen = dict(pool=pool, baseline=dict.fromkeys(names, STABLE), review=names, direct=[])
    scored = scores(pool, likelihoods(model, vocab, x, names, pool))
    outputs = arms(frozen, scored, gate, rule, 1.0)

    refs = read(RANKING / "dubai_refs.json")
    evaluate(folder, "dubai", refs, outputs, primary="A", extra=(("C", "B"),))
    print("external evaluation complete", len(names), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    run()
