"""Learn to distinguish single-fact alternatives using only official training masks."""

import hashlib
import math
from collections import Counter

import numpy as np
import torch
from runners.captioning.candidates.caption_model import prepare_masks
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.facts.features import save, torch_save
from runners.captioning.reranking.visual_facts import claims
from torch import nn
from torch.nn import functional as F
from utils.paths import stage

OUT = stage("spatial")
OBJECTS = ("road", "building")
PLACES = ("", " on the left", " on the right", " at the top", " at the bottom")
BATCH = 192


def partition(name):
    def bucket(tag, size):
        return int(hashlib.sha256((tag + "|" + name).encode()).hexdigest(), 16) % size

    if bucket("verify-hold", 12) == 0:
        return "audit"
    return "dev" if bucket("contrast-dev", 12) == 0 else "train"


def sentence(index):
    obj, place = divmod(index, 5)
    return "The " + OBJECTS[obj] + PLACES[place] + " has changed."


def construct(rows, masks):
    pairs = []
    for i, (row, mask) in enumerate(zip(rows, masks)):
        cells = mask[:, 1:].reshape(8, 8, 2)
        mass = cells.sum(axis=(0, 1))
        parsed = [p for t in row["captions"] for p in claims(t)]
        for obj in sorted({p[0] for p in parsed}):
            if mass[obj] * 1024 < 32:
                continue
            if mass[1 - obj] == 0:
                pairs.append((i, 5 * obj, 5 * (1 - obj), "object"))
            grid = cells[:, :, obj]
            for dim, (first, second) in enumerate(((1, 2), (3, 4))):
                part = (grid[:, :4] if dim == 0 else grid[:4, :]).sum() / mass[obj]
                if min(part, 1 - part) > 0:
                    continue
                side = -1 if part > 0.5 else 1
                mentions = {p[2 + dim] for p in parsed if p[0] == obj and p[2 + dim]}
                if mentions and mentions != {side}:
                    continue
                pos, neg = (first, second) if side < 0 else (second, first)
                source = "caption+mask" if mentions else "mask"
                axis = "horizontal" if dim == 0 else "vertical"
                pairs.append((i, obj * 5 + pos, obj * 5 + neg, axis + "/" + source))
    return pairs


class PairVerifier(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.width = (dim - 3) // 2
        self.norm = nn.LayerNorm(self.width)
        self.cells = nn.Sequential(
            nn.Linear(3 * self.width + 3, 128), nn.GELU(), nn.Dropout(0.12), nn.Linear(128, 2)
        )

    def forward(self, x):
        a, b, coarse = x.float().split([self.width, self.width, 3], -1)
        a, b = self.norm(a), self.norm(b)
        cells = self.cells(torch.cat((a, b, b - a, coarse), -1)).reshape(-1, 8, 8, 2)
        areas = (cells, cells[:, :, :4], cells[:, :, 4:], cells[:, :4], cells[:, 4:])

        scores = [
            torch.logsumexp(area.flatten(1, 2), dim=1) - math.log(area.shape[1] * area.shape[2])
            for area in areas
        ]
        return torch.stack(scores, dim=2).flatten(1)


def mark(stage, **info):
    import time

    save(OUT / "status.json", dict(stage=stage, time=time.strftime("%F %T %z"), **info))
    print(stage, info, flush=True)


@torch.inference_mode()
def infer(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(BATCH)])


def pair_summary(logits, rows, donor):
    stats = {}
    for group in ("all", "object", "horizontal", "vertical"):
        sub = [p for p in rows if group == "all" or p[3].split("/")[0] == group]
        if not sub:
            continue
        ix, pos, neg = np.array([r[:3] for r in sub]).T

        def accuracy(images):
            gap = logits[images, pos] - logits[images, neg]
            return float(np.mean((gap > 0) + 0.5 * (gap == 0)))

        stats[group] = dict(n=len(sub), true_image=accuracy(ix), wrong_image=accuracy(donor[ix]))
    return stats


def train():
    torch.manual_seed(2718)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    names, x = load_features("train")
    rows = rows_for("train")
    assert names == [r["name"] for r in rows] and len(set(names)) == len(names)
    mark("building training pairs", images=len(rows))
    pairs = construct(rows, prepare_masks(rows).cpu().numpy())
    splits = [partition(n) for n in names]
    index = {s: [p for p in pairs if splits[p[0]] == s] for s in ("train", "dev", "audit")}
    assert all(index.values())
    save(
        OUT / "pair_manifest.json",
        [
            dict(
                image=names[i],
                split=splits[i],
                positive=sentence(pos),
                negative=sentence(neg),
                kind=kind,
            )
            for i, pos, neg, kind in pairs
        ],
    )
    counts = {s: dict(Counter(p[3] for p in v)) for s, v in index.items()}

    def tensor(s):
        return torch.tensor([p[:3] for p in index[s]], device=x.device)

    tr, dev = tensor("train"), tensor("dev")

    kinds = np.array([p[3].split("/")[0] for p in index["train"]])
    freq = Counter(kinds)
    weights = torch.tensor(
        [len(kinds) / (3 * freq[k]) for k in kinds], device=x.device, dtype=torch.float
    )
    model = PairVerifier(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0.02)
    best = math.inf
    best_epoch = 0
    mark("training", pairs=len(tr), batch=BATCH, counts=counts)
    for epoch in range(1, 21):
        model.train()
        for order in torch.randperm(len(tr), device=x.device).split(BATCH):
            image, pos, neg = tr[order].T
            scores = model(x[image])
            batch = torch.arange(len(order), device=x.device)
            gap = scores[batch, pos] - scores[batch, neg]
            loss = (F.softplus(-gap) * weights[order]).mean() + 0.002 * scores.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        scores = infer(model, x)
        image, pos, neg = dev.T
        dev_loss = float(F.softplus(scores[image, neg] - scores[image, pos]).mean())
        if not math.isfinite(dev_loss):
            raise RuntimeError("non-finite ranking loss")
        if dev_loss < best - 0.0005:
            best, best_epoch = dev_loss, epoch
            torch_save(OUT / "pair_model.pt", model.state_dict())
        mark("training", epoch=epoch, best_epoch=best_epoch, batch=BATCH, dev_loss=dev_loss)
        if epoch - best_epoch >= 4:
            break
    model.load_state_dict(torch.load(OUT / "pair_model.pt", weights_only=True))
    scores = infer(model, x).cpu().numpy()
    ids = np.array([i for i, s in enumerate(splits) if s == "audit"])
    perm = np.random.default_rng(1703).permutation(ids)
    donor = np.arange(len(rows))
    donor[perm] = np.roll(perm, 1)
    save(
        OUT / "training.json",
        dict(
            dim=x.shape[-1],
            counts=counts,
            best_epoch=best_epoch,
            epochs=epoch,
            best_dev_loss=best,
            images=dict(Counter(splits)),
            audit=pair_summary(scores, index["audit"], donor),
        ),
    )
    return model


def score_caption(text, logits):
    components = []
    for obj, _, horizontal, vertical, _ in claims(text):
        base = obj * 5
        components.append(np.tanh((logits[base] - logits[(1 - obj) * 5]) / 2))
        for side, a, b in ((horizontal, 1, 2), (vertical, 3, 4)):
            if side:
                components.append(np.tanh(side * (logits[base + b] - logits[base + a]) / 2))
    return float(np.mean(components)) if components else 0.0
