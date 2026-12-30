"""Frozen LEVIR caption_gate visual FTG applied to the original Qwen + LoRA captions."""

import hashlib

import numpy as np
import torch
from nltk.translate.meteor_score import meteor_score
from runners.captioning.candidates import caption_model as cm
from runners.captioning.candidates.visual_cache import rows_for
from runners.captioning.crossfit.crossfit import HERE, bucket
from runners.captioning.events.event_policy import proba, view
from runners.captioning.events.local_head import FOLDS, EventHead, predict
from runners.captioning.events.tiles import BOXES, EDGE
from runners.captioning.events.tiles import ROOT as EVENTS
from runners.captioning.events.tiles import pooled_global
from runners.captioning.facts.features import OUT as FEATURE_ROOT
from runners.captioning.facts.features import base, checkpoint, encode, read, save
from runners.captioning.gate.candidate_data import global_candidates
from runners.captioning.gate.evaluate_gate import arms, likelihoods, scores
from runners.captioning.gate.train_evidence import OUT as GATE
from runners.captioning.gate.train_evidence import spatial_grid
from runners.captioning.ranking.ranker import evaluate
from runners.captioning.routing.scene_ftg import combine, route
from utils.paths import stage

OUT = stage("transfer")
QWEN = base.W / "qwen/baseline"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def head_events(kind, names, x):
    out = {}
    for k in range(FOLDS):
        ids = [j for j, n in enumerate(names) if bucket(n, "fresh-event-fold", FOLDS) == k]
        if ids:
            head = EventHead().cuda().eval()
            head.load_state_dict(torch.load(EVENTS / f"{kind}_{k}.pt", weights_only=True))
            out.update(predict(head, x, torch.tensor(ids, device="cuda"), names))
    assert set(out) == set(names)
    return out


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest = read(QWEN / "predicted.json")
    assert manifest["folder"] == "pred_" + digest(QWEN / "best.pt")[:16]
    qrows = [read(p) for p in sorted((QWEN / manifest["folder"]).glob("*.json"))]
    caps = {r["name"]: r["text"] for r in qrows}
    rows = {r["name"]: r for r in rows_for("test")}
    assert len(caps) == len(qrows) == 1929 and caps.keys() == rows.keys()
    primary = ["zoom", "caption", 1987, 0, 5]
    frozen = GATE / "zoom_caption_s1987_f0"
    gate = read(frozen / "frozen_gate.json")
    rule_path = base.W / "routing/scene_rule.json"
    rule = read(rule_path)
    save(
        OUT / "protocol.json",
        dict(
            n=len(caps),
            qwen_checkpoint=manifest["folder"],
            verifier=digest(frozen / "best.pt"),
            gate=digest(frozen / "frozen_gate.json"),
            routing=digest(rule_path),
            primary=primary,
            review_fraction=1.0,
            contrasts=["C-Qwen", "C-B"],
            split="official test",
            adaptation="none",
        ),
    )
    names = sorted(n for n, t in caps.items() if base.normalize(t) in base.STABLE)
    events = read(EVENTS / "test_events.json")
    priors = read(HERE / "test_priors.json")
    missing = set(names) - events.keys()
    for shard in read(FEATURE_ROOT / "features/test.json"):
        if not missing:
            break
        pack = torch.load(FEATURE_ROOT / "features" / shard, map_location="cpu", weights_only=True)
        idx = [i for i, n in enumerate(pack["names"]) if n in missing]
        if idx:
            ids = [pack["names"][i] for i in idx]
            coarse = pooled_global(pack["features"][idx].cuda())
            for n, e in head_events("coarse", ids, coarse).items():
                events[n] = {"coarse": e}
            missing.difference_update(ids)
    net = None
    if missing:
        net = checkpoint()
        ids = sorted(missing)
        for off in range(0, len(ids), 8):
            sub = ids[off : off + 8]
            batch = torch.stack([base.rgb(rows[n]) for n in sub])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                maps = encode(net, batch).cuda()
            for n, e in head_events("coarse", sub, pooled_global(maps)).items():
                events[n] = {"coarse": e}
    low = np.array(
        [view(events[n]["coarse"]) + [priors[n][k] for k in ("p", "obj_p", "act_p")] for n in names]
    )
    direct, reviewed = route(names, low, rule, "uncertainty")
    direct = [n for n, use in zip(names, direct) if use]
    review = [n for n, use in zip(names, reviewed) if use]
    needed = sorted(set(direct + review))
    print("Qwen no-change, direct, review", len(names), len(direct), len(review), flush=True)
    locations = {n: i for i, n in enumerate(names)}
    cached = torch.load(GATE / "test_visual.pt", weights_only=True, map_location="cpu")
    grids = dict(zip(cached["names"], cached["zoom"]))
    missing_zoom = [n for n in review if n not in grids or "zoom" not in events[n]]
    if missing_zoom and net is None:
        net = checkpoint()
    for off in range(0, len(missing_zoom), 4):
        ids = missing_zoom[off : off + 4]
        batch = torch.stack([base.rgb(rows[n]) for n in ids])
        patches = torch.stack(
            [batch[:, :, :, y : y + EDGE, x : x + EDGE] for y, x in BOXES], 1
        ).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = torch.cat([encode(net, part) for part in patches.split(8)]).cuda()
        raw = raw.reshape(len(ids), 4, *raw.shape[1:])
        grids.update(zip(ids, spatial_grid(raw).cpu()))
        for n, e in head_events("zoom", ids, raw).items():
            events[n]["zoom"] = e
    del net
    torch.cuda.empty_cache()
    cached_pool = read(GATE / "test_pool.json")["pool"]
    pool = {
        n: {k: cached_pool[n][k] for k in ("options", "anchor")} for n in needed if n in cached_pool
    }
    new = sorted(set(needed) - pool.keys())
    if new:
        fallback = {}
        for n in new:
            r = read(HERE / "test_pairs" / (n + ".json"))
            p = priors[n]
            fallback[n] = r["choices"].get("vision_natural", f"a {p['obj']} was {p['act']}.")
        pool.update(global_candidates("test", new, rows, fallback))
    assert pool.keys() == set(needed) and set(review).isdisjoint(direct)
    coarse = low[[locations[n] for n in review]]
    zoom = proba(combine(coarse, np.array([view(events[n]["zoom"]) for n in review])), rule["zoom"])
    for n, p, z in zip(review, proba(coarse, rule["coarse"]), zoom):
        pool[n].update(p=float(p), zoom=float(z))
    spec = torch.load(frozen / "best.pt", weights_only=True)
    model = cm.Captioner(spec["dim"], len(spec["vocab"])).cuda().eval()
    model.load_state_dict(spec["model"])
    values = likelihoods(
        model, spec["vocab"], torch.stack([grids[n] for n in review]).cuda(), review, pool
    )
    predictions = arms(
        dict(pool=pool, review=review, direct=direct, baseline=caps),
        scores(pool, values),
        gate["model"],
        gate["cuts"]["1.0"],
        1.0,
    )
    for texts in predictions.values():
        assert all(texts[n] == caps[n] for n in caps.keys() - set(needed))
    save(
        OUT / "routing.json",
        dict(direct=direct, review=review, new_candidates=new, new_zoom=missing_zoom),
    )
    predictions["Qwen"] = caps
    save(OUT / "frozen_predictions.json", predictions)
    refs = {r["name"]: [base.normalize(t) for t in r["refs"]] for r in qrows}
    truth = {r["name"]: r["changed"] for r in qrows}
    evaluate(OUT, "test", refs, predictions, truth, primary="Qwen", full=False, extra=(("C", "B"),))
    report = read(OUT / "test_metrics.json")
    meteor = {}
    for arm, texts in predictions.items():
        vals = []
        for n, t in texts.items():
            key = (n, base.normalize(t))
            if key not in meteor:
                meteor[key] = meteor_score([r.split() for r in refs[n]], key[1].split())
            vals.append(meteor[key])
        report["arms"][arm]["NLTK_METEOR"] = float(100 * np.mean(vals))
    old = read(QWEN / "metrics.json")
    for k in ("BLEU4", "CIDEr", "ROUGE_L", "NLTK_METEOR"):
        assert abs(report["arms"]["Qwen"][k] - old[k]) < 1e-4, (
            k,
            report["arms"]["Qwen"][k],
            old[k],
        )
    save(OUT / "verified_report.json", report)
    print("verified", report["paired"]["C-Qwen"], report["paired"]["C-B"], flush=True)


if __name__ == "__main__":
    run()
