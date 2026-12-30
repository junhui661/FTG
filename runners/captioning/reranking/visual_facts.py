"""LEVir caption fact verifier. Only the training stage reads reference masks."""

import hashlib
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from runners.captioning.candidates.caption_model import prepare_masks
from runners.captioning.candidates.visual_cache import load_features, rows_for
from runners.captioning.facts.features import base, read, save, torch_save
from torch import nn
from torch.nn import functional as F
from utils.paths import stage

OUT = stage("reranking")
OBJECT = (
    re.compile(r"\b(?:roads?|streets?|highways?|paths?|lanes?)\b"),
    re.compile(
        r"\b(?:buildings?|houses?|villas?|apartments?|warehouses?|factories|factory|residential areas?)\b"
    ),
)
ACTION = re.compile(
    r"\b(?P<added>built|constructed|added|appears?|appeared|emerges?|emerged|erected|show(?:s)? up)"
    r"\b|\b(?P<removed>removed|demolished|disappears?|disappeared|torn down|destroyed)"
    r"\b|\b(?P<expanded>widened|expanded|extended|enlarged)\b"
)
DIR = {"added": 0, "removed": 1, "expanded": 2}
RELATION = re.compile(
    r"\b(?:next to|beside|alongside|near|between|along|behind|with|leading to|connected to|on both sides of)\b"
)
POSITION = re.compile(r"\b(left|right|upper|lower|top|bottom|middle|center|centre)\b")


@lru_cache(maxsize=30000)
def claims(caption):
    """Keep active subjects of unambiguous change predicates and scene-relative locations."""
    text = base.normalize(caption.replace("-", " "))
    out = []
    for clause in re.split(
        r"\band then\b|\bwhile\b|[,;]|\band (?=(?:a |an |the |some |many |several |two )?[^ ]+ (?:appears?|disappears?|is |are ))",
        text,
    ):
        verbs = list(ACTION.finditer(clause))
        if len(verbs) != 1 or re.search(r"\b(?:no|not|never|without)\b", clause):
            continue
        verb = verbs[0]
        subject = RELATION.split(clause[: verb.start()], maxsplit=1)[0]
        subject = re.split(
            r"\b(?:on|in|at|of) the (?:left|right|top|bottom|upper|lower|middle|center|centre|road|street|grass|wasteland)\b",
            subject,
            maxsplit=1,
        )[0]
        objs = [j for j, pattern in enumerate(OBJECT) if pattern.search(subject)]

        loc_text = RELATION.split(clause, maxsplit=1)[0]
        relative = re.search(
            r"\b(?:upper |lower |top |bottom )?(?:left|right|top|bottom|upper|lower|middle|center|centre)(?: side| corner| part)? of (?:(?:the|a|an) )?(\w+)",
            loc_text,
        )
        if relative and relative.group(1) not in {"scene", "image", "picture"}:
            loc_text = loc_text[: relative.start()]
        loc = set(POSITION.findall(loc_text))
        x = -1 if "left" in loc else 1 if "right" in loc else 0
        y = -1 if loc & {"top", "upper"} else 1 if loc & {"bottom", "lower"} else 0
        center = bool(loc & {"middle", "center", "centre"})
        if {"left", "right"} <= loc or (loc & {"top", "upper"} and loc & {"bottom", "lower"}):
            x = y = 0
            center = False
        for obj in objs:
            out.append((obj, DIR[verb.lastgroup], x, y, center))
    return tuple(dict.fromkeys(out))


class VisualVerifier(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.width = (dim - 3) // 2
        self.norm = nn.LayerNorm(self.width)
        self.project = nn.Sequential(
            nn.Linear(3 * self.width + 3, 128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
        )
        self.map = nn.Linear(96, 3)
        self.head = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 4))

    def forward(self, features):
        a, b, s = features.float().split([self.width, self.width, 3], -1)
        a, b = self.norm(a), self.norm(b)
        cells = self.project(torch.cat([a, b, b - a, s], -1))
        logits = self.map(cells)
        weights = (logits.softmax(-1)[:, :, 1:] + s[:, :, 1:].clamp_min(0) + 0.002).transpose(1, 2)
        regional = (weights @ cells) / weights.sum(-1, keepdim=True)
        pooled = cells.mean(1, keepdim=True).expand_as(regional)
        head = self.head(torch.cat([pooled, regional], -1))
        return logits, head[:, :, 0], head[:, :, 1:]


def loss(model, x, masks, presence, actions):
    logits, pred, dirs = model(x)
    target = masks * masks.new_tensor([0.45, 2.0, 2.0])
    seg = -(target * logits.log_softmax(-1)).sum() / target.sum()
    det = F.binary_cross_entropy_with_logits(pred, presence)
    valid = actions.ge(0)
    direct = F.cross_entropy(dirs[valid], actions[valid]) if valid.any() else dirs.sum() * 0
    return seg + 0.65 * det + 0.45 * direct


def train():
    torch.manual_seed(671)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    rows = rows_for("train")
    names, x = load_features("train")
    assert names == [r["name"] for r in rows]
    masks = prepare_masks(rows)

    present = (masks[:, :, 1:].mean(1) >= 4 / (256 * 256)).float()
    actions = np.full((len(rows), 2), -1, dtype=np.int64)
    present_cpu = present.cpu().numpy()
    for i, row in enumerate(rows):
        votes = [Counter(), Counter()]
        for t in row["captions"]:
            for o, d in {(c[0], c[1]) for c in claims(t)}:
                votes[o][d] += 1
        for o, v in enumerate(votes):
            if present_cpu[i, o] and len(v) == 1 and max(v.values()) >= 2:
                actions[i, o] = next(iter(v))
    valid = torch.tensor(
        [
            int(hashlib.sha256(("verify-hold|" + n).encode()).hexdigest(), 16) % 12 == 0
            for n in names
        ],
        device="cuda",
    )
    tr, va = (~valid).nonzero().flatten(), valid.nonzero().flatten()
    labels = torch.as_tensor(actions, device="cuda")
    counts = [[int((labels[tr, o] == d).sum()) for d in range(3)] for o in range(2)]
    model = VisualVerifier(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.015)
    best = math.inf
    history = []
    for epoch in range(1, 21):
        model.train()
        for ix in tr[torch.randperm(len(tr), device="cuda")].split(128):
            batch_loss = loss(model, x[ix], masks[ix], present[ix], labels[ix])
            opt.zero_grad(set_to_none=True)
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        model.eval()
        with torch.no_grad():
            value = sum(
                float(loss(model, x[ix], masks[ix], present[ix], labels[ix])) * len(ix)
                for ix in va.split(128)
            ) / len(va)
        history.append(value)
        if not math.isfinite(value):
            raise ValueError("non-finite visual validation loss")
        if value < best - 0.0005:
            best, best_epoch = value, epoch
            torch_save(OUT / "verifier.pt", model.state_dict())
        save(
            OUT / "training.json",
            dict(
                epochs=epoch,
                best_epoch=best_epoch,
                validation_loss=history,
                fit=len(tr),
                internal_holdout=len(va),
                direction_votes=counts,
                dim=x.shape[-1],
            ),
        )
        print("verifier epoch", epoch, "internal loss", round(value, 4), flush=True)
        if epoch - best_epoch >= 4:
            break


@torch.inference_mode()
def evidence(x):
    info = read(OUT / "training.json")
    model = VisualVerifier(info["dim"]).cuda().eval()
    model.load_state_dict(torch.load(OUT / "verifier.pt", weights_only=True))
    result = []
    for batch in x.split(128):
        cells, objects, directions = model(batch)
        spatial = cells.softmax(-1)[:, :, 1:].reshape(-1, 8, 8, 2)
        result.extend(
            zip(
                objects.sigmoid().cpu().numpy(),
                directions.softmax(-1).cpu().numpy(),
                spatial.cpu().numpy(),
            )
        )
    return result


def fact_score(text, image, counts):
    facts = claims(text)
    if not facts:
        return 0.0
    obj, direction, grid = image
    values = []
    for k, d, x, y, center in facts:

        total = float(obj[k]) - 0.5
        if min(counts[k][d], sum(counts[k]) - counts[k][d]) >= 12:
            total += 0.45 * (float(direction[k, d]) - 0.5)
        if x or y or center:
            xs = (
                slice(0, 4)
                if x < 0
                else slice(4, 8) if x > 0 else slice(2, 6) if center else slice(None)
            )
            ys = (
                slice(0, 4)
                if y < 0
                else slice(4, 8) if y > 0 else slice(2, 6) if center else slice(None)
            )
            g = grid[:, :, k]
            region = g[ys, xs]
            ratio = (region.mean() + 0.001) / (g.mean() + 0.001)
            total += 0.55 * float(np.clip(np.log(ratio), -1.5, 1.5))
        values.append(total)
    return sum(values) / len(values)


if __name__ == "__main__":
    train()
