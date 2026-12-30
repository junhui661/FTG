"""Paired LEVIR validation experiment on change facts, with frozen SDAR weights."""

import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from runners.captioning.grounding.data import array
from runners.captioning.grounding.evaluate import STABLE, Cider, normalize
from runners.captioning.grounding.train import ROOT, W, restore, save_json
from runners.captioning.visual_choice import visual_choice as v
from utils.paths import stage

OUT = stage("evidence")
HISTORY = W / "visual_choice" / "rows"
NEG = {"no", "nothing", "identical", "unchanged", "same", "difference"}
FACT = NEG | {"change", "changes", "changed", "scene", "scenes", "occurred", "before"}
CLASSES = ("road", "building")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rgb(row):
    return torch.from_numpy(np.stack([array(p, "RGB") for p in row["paths"][:2]])).permute(
        0, 3, 1, 2
    )


def calibration(name):
    return int(hashlib.sha256(("holdout" + name).encode()).hexdigest(), 16) % 2 == 0


def fact_score(net, views, sentence, word):
    ids, offsets = v.offsets(net.tok, sentence)
    at = sentence.index(word)
    positions = [
        len(net.prefix) + i for i, (a, b) in enumerate(offsets) if a < at + len(word) and b > at
    ]
    prompt = net.prefix.tolist() + ids + [v.EOS[0]]
    prompt += [v.MASK] * (-len(prompt) % v.BLOCK)
    seq = net.prefix.new_tensor(prompt).repeat(len(views), 1)
    select = torch.zeros_like(seq, dtype=torch.bool)
    select[:, positions] = True
    targets = seq[select].clone()
    seq[select] = v.MASK
    assert len(positions) > 0
    scores = net.denoise(seq, views, select).log_softmax(-1)
    return scores.gather(1, targets[:, None]).reshape(len(views), -1).mean(1)


def evidence(net, pairs):

    _, seg = net.visual_prefix(pairs)
    probs = seg.float().softmax(1)
    pooled = F.avg_pool2d(probs[:, 1:], 3, 1)
    _, _, h, w = pooled.shape
    sel = pooled.flatten(1).argmax(1).tolist()
    crops, meta = [], []
    for pair, flat in zip(pairs, sel):
        cls, loc = divmod(flat, h * w)
        y, x = divmod(loc, w)
        cy, cx = ((y + 1.5) * 256 / seg.shape[-2], (x + 1.5) * 256 / seg.shape[-1])
        top, left = [min(160, max(0, round(t) - 48)) for t in (cy, cx)]
        crops.append(pair[:, :, top : top + 96, left : left + 96])
        meta.append((CLASSES[cls], left, top))
    crops = torch.stack(crops)

    features = net.vision(crops)
    outputs = []
    for a, b in ((0, 1), (0, 0), (1, 1), (1, 0)):
        corrected, _ = net.temporal(features[:, [a, b]])
        pooled_features = F.adaptive_avg_pool2d(corrected.flatten(0, 1).permute(0, 3, 1, 2), (8, 8))
        tokens = net.base.model.multi_modal_projector(pooled_features.flatten(2).transpose(1, 2))
        outputs.append(tokens.reshape(len(crops), 128, -1))
    ab, aa, bb, ba = outputs

    def presence(z):
        return fact_score(net, z, "some changes are visible.", "some") - fact_score(
            net, z, "no changes are visible.", "no"
        )

    contrast = presence(ab) - (presence(aa) + presence(bb)) / 2
    results = [None] * len(pairs)
    for obj in CLASSES:
        group = [i for i, m in enumerate(meta) if m[0] == obj]
        if not group:
            continue

        def margin(z, a, b):
            return fact_score(net, z[group], f"a {obj} is {a}.", a) - fact_score(
                net, z[group], f"a {obj} is {b}.", b
            )

        before, after = margin(aa, "present", "absent"), margin(bb, "present", "absent")
        delta = after - before
        direction = lambda z: (
            fact_score(net, z[group], f"a {obj} was added.", "added")
            - fact_score(net, z[group], f"a {obj} was removed.", "removed")
        )
        d_ab, d_ba = direction(ab), direction(ba)
        for j, i in enumerate(group):
            sign = 1 if delta[j].item() >= 0 else -1
            support = min(
                float(contrast[i]),
                abs(float(delta[j])),
                sign * float(d_ab[j]),
                sign * float(d_ab[j] - d_ba[j]),
            )
            action = "added" if sign > 0 else "removed"
            _, left, top = meta[i]
            results[i] = dict(
                object=obj,
                action=action,
                box=[left, top, left + 96, top + 96],
                change_contrast=float(contrast[i]),
                before=float(before[j]),
                after=float(after[j]),
                direction_ab=float(d_ab[j]),
                direction_ba=float(d_ba[j]),
                support=support,
                candidate=f"a {obj} was {action}.",
            )
    return results


__all__ = [
    "v",
    "Cider",
    "STABLE",
    "normalize",
    "array",
    "W",
    "ROOT",
    "save_json",
    "restore",
    "read",
    "rgb",
    "calibration",
    "fact_score",
    "evidence",
    "NEG",
    "FACT",
    "CLASSES",
]
