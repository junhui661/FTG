"""Physically skip unused RGB crops; generate paired full vs zoom-informed descriptions."""

import argparse
import time

import numpy as np
import torch
from runners.captioning.crossfit.crossfit import HERE as CROSSFIT
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.paired import selected
from runners.captioning.events.event_policy import (
    CAPS,
    flags,
    gate_values,
    proba,
    route_input,
    summarize,
    view,
)
from runners.captioning.events.local_head import FOLDS, EventHead, predict
from runners.captioning.events.tiles import BOXES, EDGE, ROOT
from runners.captioning.facts.decoders import Gate, Vocabulary, instrument, run
from runners.captioning.facts.features import base, checkpoint, encode, read, save
from runners.captioning.facts.verifier import ACTS, OBJS, facts
from torch.nn import functional as F


def project(net, raw):
    h, _ = net.temporal(raw)
    h = F.adaptive_avg_pool2d(h.flatten(0, 1).permute(0, 3, 1, 2), (8, 8))
    return net.base.model.multi_modal_projector(h.flatten(2).transpose(1, 2)).reshape(1, 128, -1)


def fuse(raw, crop, box):

    y, x = box
    side = raw.shape[2]
    axis = (torch.arange(side, device=raw.device) + 0.5) * 256 / side
    gy, gx = torch.meshgrid((axis - y) * 2 / EDGE - 1, (axis - x) * 2 / EDGE - 1, indexing="ij")
    grid = torch.stack((gx, gy), -1)[None].expand(2, -1, -1, -1)
    patched = F.grid_sample(
        crop[0].permute(0, 3, 1, 2).float(), grid, align_corners=False, padding_mode="border"
    )
    weight = (1 - torch.maximum(gx.abs(), gy.abs())).clamp(0, 0.5)[None, None, :, :, None]
    return (raw.float() * (1 - weight) + patched.permute(0, 2, 3, 1)[None] * weight).to(raw.dtype)


@torch.inference_mode()
def main(split):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    rows = selected(split, base.v.load_rows(base.ROOT / "data"))
    by = {r["name"]: r for r in rows}
    events = read(ROOT / f"{split}_events.json")
    f = read(ROOT / "frozen.json")
    m = f["models"]
    names = []
    original = {}
    text = {}
    low = []
    for row in rows:
        n = row["name"]
        rec = read(CROSSFIT / (split + "_pairs") / (n + ".json"))
        original[n] = rec["original"]
        if base.normalize(original[n]) not in base.STABLE:
            continue
        names.append(n)
        p = rec["prior"]
        low.append(view(events[n]["coarse"]) + [p["p"], p["obj_p"], p["act_p"]])
        text[n] = rec["choices"].get("vision_natural", f"a {p['obj']} was {p['act']}.")

    low = np.asarray(low)
    co = proba(low, m["coarse"])
    v = gate_values(route_input(co, low), m["route"])
    acquire = flags(names, co, v, f["coarse_cut"])["targeted"]
    ids = np.flatnonzero(acquire)
    stored = read(ROOT / f"{split}_routes.json")
    assert ids.tolist() == [i for i, n in enumerate(names) if stored[n]["targeted"]]
    heads = []
    for k in range(FOLDS):
        head = EventHead().cuda().eval()
        head.load_state_dict(torch.load(ROOT / f"zoom_{k}.pt", weights_only=True))
        heads.append(head)
    net = checkpoint()
    torch.cuda.synchronize()
    start = time.monotonic()
    scores = co.copy()
    fresh = {}
    for group in (ids[i : i + 8] for i in range(0, len(ids), 8)):
        sample = [names[i] for i in group]
        batch = torch.stack([base.rgb(by[n]) for n in sample])
        parts = torch.stack(
            [batch[:, :, :, y : y + EDGE, x : x + EDGE] for y, x in BOXES], 1
        ).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.cat([encode(net, b) for b in parts.split(16)]).cuda()
        z = z.reshape(len(group), 4, *z.shape[1:])
        for k, head in enumerate(heads):
            idx = torch.tensor(
                [j for j, n in enumerate(sample) if bucket(n, "fresh-event-fold", FOLDS) == k],
                device="cuda",
                dtype=torch.long,
            )
            fresh.update(predict(head, z, idx, sample))
        hi = np.asarray([view(fresh[n]) for n in sample])
        lo = low[group]
        joint = np.column_stack(
            (lo, hi, hi[:, 0] - lo[:, 0], hi[:, 3:7].max(1) - lo[:, 3:7].max(1))
        )
        scores[group] = proba(joint, m["zoom"])
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    realizer = Vocabulary(net)
    scope, fn = instrument()
    records = {}
    mincut = min(f["thresholds"][str(b)]["targeted"] for b in CAPS)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in ids:
            if scores[j] < mincut:
                continue
            n = names[j]
            p = fresh[n]
            i = int(np.argmax(p["obj"]))
            a = int(np.argmax(p["action"][i]))
            obj, act = OBJS[i], ACTS[a]
            tile = int(np.asarray(p["regions"])[:, i].argmax())
            y, x = BOXES[tile]
            pair = base.rgb(by[n])[None]
            raw = net.vision(pair)
            roi = net.vision(pair[:, :, :, y : y + EDGE, x : x + EDGE])
            seed = {
                "added": "a new " + obj,
                "removed": "a " + obj + " was removed",
                "expanded": "a " + obj + " was expanded",
            }[act]
            prefix = torch.cat(
                (net.prefix, net.prefix.new_tensor(net.tok.encode(seed, add_special_tokens=False)))
            )
            rec = dict(object=obj, action=act, tile=tile)
            for label, vis in (
                ("full", project(net, raw)),
                ("regional", project(net, fuse(raw, roi, BOXES[tile]))),
            ):
                g = Gate("plain", n, dict(obj=obj, act=act), False, realizer, len(net.prefix))
                draft = run(net, vis, scope, fn, g, prefix)
                rec[label] = draft if facts(draft) == ({obj}, {act}) else f"a {obj} was {act}."
            records[n] = rec
    report = {}
    for b in CAPS:
        key = str(b)
        cut = f["thresholds"][key]["targeted"]
        basecaps = read(ROOT / f"{split}_captions_{key}.json")
        caps = dict(native=original, old_value=basecaps["old_value"], cached=basecaps["targeted"])
        for label in ("online", "full", "regional"):
            cs = original.copy()
            for j, n in enumerate(names):
                if scores[j] >= cut:
                    cs[n] = records[n][label] if label != "online" and acquire[j] else text[n]
            caps[label] = cs
        report[key] = summarize(
            rows,
            caps,
            [
                ("online", "native"),
                ("online", "old_value"),
                ("online", "cached"),
                ("regional", "full"),
                ("regional", "online"),
                ("regional", "native"),
            ],
        )
        report[key]["online_cache_different"] = sum(
            caps["cached"][n] != caps["online"][n] for n in original
        )
        save(ROOT / f"{split}_online_{key}_captions.json", caps)
    save(
        ROOT / f"{split}_online_summary.json",
        dict(
            budgets=report,
            n_native_stable=len(names),
            scenes_with_new_RGB=len(ids),
            RGB_crop_pairs=4 * len(ids),
            fresh_visual_seconds=elapsed,
            seconds_exclude="cached global predictions, model loading, optional caption rendering",
            rewrites=records,
        ),
    )
    print(split, "online", report["0.005"]["arms"]["online"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("val", "test"))
    main(p.parse_args().split)
