"""Decode LEVIR-CC with the trained adapter. No segmentation labels enter generation."""

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from nltk.translate.meteor_score import meteor_score
from PIL import Image
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge
from runners.captioning.grounding.data import (
    OBJECTS,
    background_mask,
    evidence,
    load_rows,
    sample,
)
from runners.captioning.grounding.sdar import GroundedSDAR
from runners.captioning.grounding.train import (
    MODEL,
    ROOT,
    SEED,
    corrupt,
    pack,
    restore,
    save_json,
)
from third_party.sdar.generate import block_diffusion_generate

STABLE = {
    "the scene is the same as before",
    "there is no difference",
    "the two scenes seem identical",
    "no change has occurred",
    "almost nothing has changed",
}
DIRECTION = {
    "appearance": r"\b(new|built|constructed|appeared|added|erected)\b",
    "disappearance": r"\b(demolished|removed|disappeared|razed)\b",
}


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()))


def describe_data():
    test = load_rows(ROOT / "data")["test"]
    jobs = [
        dict(
            bench="LEVIR",
            name=r["name"],
            imgs=r["paths"][:2],
            mask=r["paths"][2],
            refs=r["captions"],
            changed=r["changed"],
        )
        for r in test
    ]
    return jobs


@torch.no_grad()
def sensitivity(net, classes):

    rows = load_rows(ROOT / "data")["val"]
    rows = sorted(rows, key=lambda r: hashlib.sha256(r["name"].encode()).digest())
    results = []
    scanned = 0
    for row in rows:
        scanned += 1
        images, mask = sample(row)
        rng = random.Random(row["name"])
        for text in row["captions"]:
            spans, fg = evidence(text, mask, classes)
            if not spans:
                continue
            bg = background_mask(fg, mask, rng)
            if bg is None:
                continue
            ex = corrupt(net, text, rng, spans)
            if not any(ex[2]):
                continue
            ids, targets, sel = pack([ex] * 3, net.device)
            pairs = images[None].repeat(3, 1, 1, 1, 1)
            for i, where in enumerate((fg, bg), 1):
                pairs[i].masked_fill_(where[None, None], 127)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vis, _ = net.visual_prefix(pairs)
                logit = net.denoise(ids, vis, sel)
                losses = (
                    F.cross_entropy(logit, targets[sel], reduction="none")
                    .reshape(3, -1)
                    .mean(1)
                    .tolist()
                )
            results.append(
                dict(
                    name=row["name"],
                    caption=text,
                    area=int(fg.sum()),
                    nll=losses[0],
                    nll_foreground=losses[1],
                    nll_background=losses[2],
                    gap=losses[1] - losses[2],
                )
            )
            break
        if len(results) == 128:
            break
    mean = float(np.mean([r["gap"] for r in results])) if results else None
    return dict(
        scanned=scanned, eligible_used=len(results), mean_fg_minus_bg_nll=mean, rows=results
    )


def summary(rows):
    ref = {r["name"]: [normalize(s) for s in r["refs"]] for r in rows}
    out = {r["name"]: [normalize(r["text"])] for r in rows}
    bleu, _ = Bleu(4).compute_score(ref, out, verbose=0)
    cider, _ = Cider().compute_score(ref, out)
    rouge, _ = Rouge().compute_score(ref, out)
    meteor = np.mean([meteor_score([s.split() for s in ref[k]], out[k][0].split()) for k in ref])
    ans = dict(
        n=len(rows),
        BLEU4=100 * float(bleu[3]),
        CIDEr=100 * float(cider),
        ROUGE_L=100 * float(rouge),
        NLTK_METEOR=100 * float(meteor),
        mean_seconds=float(np.mean([r["seconds"] for r in rows])),
    )
    if rows[0]["bench"] == "LEVIR":
        counts = Counter()
        stable_names = {r["name"] for r in rows if not r["changed"]}
        assert len(stable_names) == 965
        for k, refs in ref.items():
            text = out[k][0]
            stable = k in stable_names
            pred_stable = text in STABLE
            counts["stable_n" if stable else "changed_n"] += 1
            counts["stable_outside_official_templates"] += int(stable and not pred_stable)
            counts["changed_predicted_stable_template"] += int(not stable and pred_stable)
            if stable and not pred_stable:
                denied = re.search(
                    r"\b(no|not|unchanged|same|identical|nothing|without|neither)\b", text
                )
                asserted = any(re.search(rx, text) for rx in DIRECTION.values())
                counts["stable_explicit_unnegated_direction_claim"] += int(not denied and asserted)
            if stable:
                continue
            for name, lex in (("object", OBJECTS), ("direction", DIRECTION)):
                mentions = {
                    key: sum(bool(re.search(rx, s)) for s in refs) for key, rx in lex.items()
                }
                voted = {key for key, n in mentions.items() if n >= 3}
                if len(voted) != 1:
                    continue
                prediction = {key for key, rx in lex.items() if re.search(rx, text)}
                counts[name + "_majority_reference_n"] += 1
                counts[name + "_missed_reference"] += int(not voted & prediction)
                counts[name + "_opposing_only"] += int(bool(prediction) and not prediction & voted)
        ans["template_and_lexical_proxies"] = dict(counts)
        if rows[0].get("seg_confusion") is not None:
            matrix = np.sum([r["seg_confusion"] for r in rows], axis=0)
            union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
            ans["test_change_mask_IoU"] = {
                name: float(matrix[i, i] / union[i])
                for i, name in enumerate(("background", "road", "building"))
            }
        ans["metric_notes"] = (
            "COCO BLEU/CIDEr/ROUGE, lowercase word normalization; NLTK METEOR. Template and vocabulary matches are proxies for semantic error."
        )
    return ans


def main(arm):
    out = ROOT / arm
    path = out / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = GroundedSDAR(MODEL, arm)
    restore(net, ck["weights"])
    save_json(out / "validation_grounding.json", sensitivity(net, ck["settings"]["class_ids"]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    pred = out / ("predictions_" + digest)
    pred.mkdir(exist_ok=True)
    jobs = describe_data()
    all_rows = []
    for i, j in enumerate(jobs):
        dest = pred / (j["bench"] + "_" + j["name"] + ".json")
        if dest.is_file():
            record = json.loads(dest.read_text())
        else:
            pair = []
            for source in j["imgs"]:
                with Image.open(source) as im:
                    pair.append(torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1))
            torch.manual_seed(SEED)
            start = time.monotonic()
            text, pred_mask = net.caption(
                torch.stack(pair), block_diffusion_generate, return_seg=True
            )
            record = dict(
                bench=j["bench"],
                name=j["name"],
                refs=j["refs"],
                changed=j.get("changed"),
                text=text,
                seconds=time.monotonic() - start,
            )
            if pred_mask is not None and "mask" in j:
                with Image.open(j["mask"]) as im:
                    raw = np.array(im.convert("RGB"))[:, :, 0]
                truth = np.where(raw == 255, 2, raw == 128)
                record["seg_confusion"] = (
                    np.bincount((3 * truth + pred_mask).ravel(), minlength=9).reshape(3, 3).tolist()
                )
            save_json(dest, record)
        all_rows.append(record)
        if i < 3 or (i + 1) % 25 == 0:
            save_json(
                out / "eval_progress.json",
                dict(
                    done=i + 1,
                    total=len(jobs),
                    mean_seconds=np.mean([r["seconds"] for r in all_rows]),
                ),
            )
    del net
    torch.cuda.empty_cache()
    metrics = {b: summary([r for r in all_rows if r["bench"] == b]) for b in ("LEVIR",)}
    save_json(out / "metrics.json", metrics)
    if arm == "adapter_only":
        arms = ("baseline", "adapter_only", "grounded")
        if not all((ROOT / a / "metrics.json").is_file() for a in arms):
            return
        scores = {a: json.loads((ROOT / a / "metrics.json").read_text()) for a in arms}
        report = {}
        for bench in metrics:
            assert len({scores[a][bench]["n"] for a in arms}) == 1
            report[bench] = {a: scores[a][bench] for a in arms}
        # Hold the original reference votes fixed, expand only prediction-side inflections.
        pred_direction = {**DIRECTION, "appearance": DIRECTION["appearance"] + r"|\bappears?\b"}
        for a in arms:
            checkpoint_digest = hashlib.sha256((ROOT / a / "best.pt").read_bytes()).hexdigest()[:16]
            predictions = ROOT / a / ("predictions_" + checkpoint_digest)
            files = list(predictions.glob("LEVIR_*.json"))
            assert len(files) == 1929
            eligible = missed = 0
            for file in files:
                row = json.loads(file.read_text())
                if not row["changed"]:
                    continue
                voted = [
                    k
                    for k, rx in DIRECTION.items()
                    if sum(bool(re.search(rx, normalize(s))) for s in row["refs"]) >= 3
                ]
                if len(voted) == 1:
                    eligible += 1
                    missed += int(not re.search(pred_direction[voted[0]], normalize(row["text"])))
            assert eligible == 608
            report["LEVIR"][a]["direction_inflection_check"] = {
                "eligible": eligible,
                "missed": missed,
            }
        save_json(out / "three_arm_comparison.json", report)
        return
    other = ROOT / ("baseline" if arm == "grounded" else "grounded") / "metrics.json"
    if other.is_file():
        both = {arm: metrics, other.parent.name: json.loads(other.read_text())}
        report = {}
        for bench in metrics:
            g, b = (both[name][bench] for name in ("grounded", "baseline"))
            assert g["n"] == b["n"]
            report[bench] = {
                "n": g["n"],
                "grounded_minus_baseline": {
                    m: g[m] - b[m] for m in ("BLEU4", "CIDEr", "ROUGE_L", "NLTK_METEOR")
                },
            }
        save_json(ROOT / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["grounded", "baseline", "adapter_only"])
    main(parser.parse_args().arm)
