"""Train scene and fact verifiers on official training data, freeze routing on calibration only."""

import argparse
import hashlib
import re
from collections import Counter

import numpy as np
import torch
from runners.captioning.facts.features import OUT, base, read, save, torch_save
from torch import nn
from torch.nn import functional as F

OBJS = ("road", "building")
ACTS = ("added", "removed", "expanded")
ACT_RX = (
    r"\b(new|built|constructed|appears?|appeared|added|erected|show(?:s|ed)? up)\b",
    r"\b(removed|demolished|disappears?|disappeared|razed|torn down)\b",
    r"\b(widened|expanded|extended|broadened)\b",
)


def facts(text):
    objects = base.v.hits(text, base.v.OBJECTS)
    actions = {k for k, rx in zip(ACTS, ACT_RX) if re.search(rx, text, re.I)}
    if re.search(r"\b(no|not|without|unchanged|identical|never)\b", text, re.I):
        return set(), set()
    return objects, actions


def target(row):
    votes = Counter()
    for cap in row["captions"]:
        obj, act = facts(cap)
        if len(obj) == len(act) == 1:
            votes[next(iter(obj)), next(iter(act))] += 1
    if not votes:
        return None
    best, n = votes.most_common(1)[0]
    return best if n >= 3 and all(k == best or v < 2 for k, v in votes.items()) else None


def load_x(split):
    shards = [
        torch.load(OUT / "features" / n, weights_only=True, map_location="cpu")
        for n in read(OUT / "features" / f"{split}.json")
    ]
    return [n for s in shards for n in s["names"]], torch.cat(
        [s["features"] for s in shards]
    ).cuda()


class Verifier(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        self.project = nn.Sequential(nn.Conv2d(387, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.context = (
            nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
            if spatial
            else nn.Identity()
        )
        self.seg = nn.Conv2d(64, 3, 1)
        self.predict = nn.Sequential(
            nn.Linear(128, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 9)
        )

    def forward(self, x):
        a, b, seg = torch.split(x.float(), [96, 96, 3], dim=1)
        h = self.context(self.project(torch.cat([a, b, b - a, (b - a).abs(), seg], 1)))
        flat = h.flatten(2)
        pool = torch.cat([flat.mean(-1), flat.topk(6, dim=-1).values.mean(-1)], 1)
        return self.predict(pool), self.seg(h)


def labels(rows):
    present = []
    obj = []
    act = []
    masks = []
    for r in rows:
        raw = torch.from_numpy(base.array(r["paths"][2], "RGB")[:, :, 0].copy())
        m = torch.where(raw == 255, 2, (raw == 128).long())
        obj.append([(m == k).any().item() for k in (1, 2)])
        soft = F.adaptive_avg_pool2d(F.one_hot(m, 3).permute(2, 0, 1).float(), (14, 14))
        masks.append(soft.half())
        y = [-100, -100]
        t = target(r)
        if t:
            y[OBJS.index(t[0])] = ACTS.index(t[1])
        act.append(y)
        present.append(r["changed"])
    return (
        torch.tensor(present, device="cuda").float(),
        torch.tensor(obj, device="cuda").float(),
        torch.tensor(act, device="cuda"),
        torch.stack(masks).cuda(),
    )


def loss(out, seg, y, o, a, m, spatial):
    l = F.binary_cross_entropy_with_logits(out[:, 0], y) + 0.5 * F.binary_cross_entropy_with_logits(
        out[:, 1:3], o
    )
    ok = a != -100
    if ok.any():
        l += 0.45 * F.cross_entropy(out[:, 3:].reshape(-1, 2, 3)[ok], a[ok])
    if spatial:
        weights = seg.new_tensor([0.35, 2.0, 2.0])[None, :, None, None]
        l += 0.65 * (-m * weights * seg.log_softmax(1)).sum() / (m * weights).sum().clamp_min(1.0)
    return l


def fit(rows):
    names, x = load_x("train")
    assert names == [r["name"] for r in rows]
    y, o, a, m = labels(rows)
    val = torch.tensor(
        [int(hashlib.sha256(("inner|" + n).encode()).hexdigest(), 16) % 10 == 0 for n in names],
        device="cuda",
    )
    train = (~val).nonzero().flatten()
    valid = val.nonzero().flatten()
    for tag, spatial, seed in (
        ("pooled", False, 41),
        ("spatial_41", True, 41),
        ("spatial_73", True, 73),
    ):
        path = OUT / (tag + ".pt")
        if path.is_file():
            continue
        torch.manual_seed(seed)
        model = Verifier(spatial).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.02)
        best = float("inf")
        best_state = None
        epochs = []
        for epoch in range(14):
            model.train()
            for idx in train[torch.randperm(len(train), device="cuda")].split(128):
                out, seg = model(x[idx])
                l = loss(out, seg, y[idx], o[idx], a[idx], m[idx], spatial)
                opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                losses = []
                for idx in valid.split(128):
                    out, seg = model(x[idx])
                    losses.append(
                        (len(idx), float(loss(out, seg, y[idx], o[idx], a[idx], m[idx], spatial)))
                    )
                value = sum(n * l for n, l in losses) / len(valid)
            epochs.append(value)
            if value < best:
                best = value
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save(
                OUT / "training_progress.json",
                dict(arm=tag, epoch=epoch + 1, epochs=14, inner_loss=value),
            )
        torch_save(path, best_state)
        save(
            OUT / (tag + "_fit.json"),
            dict(
                inner_loss=epochs, seed=seed, train=len(train), inner_holdout=len(valid), batch=128
            ),
        )


@torch.no_grad()
def predict(split):
    names, x = load_x(split)
    logits = []
    for tag in ("pooled", "spatial_41", "spatial_73"):
        model = Verifier(tag != "pooled").cuda().eval()
        model.load_state_dict(torch.load(OUT / (tag + ".pt"), weights_only=True))
        logits.append(torch.cat([model(p)[0].cpu() for p in x.split(128)]))
    main = (logits[1] + logits[2]) / 2
    scene = main[:, 0].sigmoid()
    pooled = logits[0][:, 0].sigmoid()
    obj = main[:, 1:3].sigmoid()
    act = main[:, 3:].reshape(-1, 2, 3).softmax(-1)
    result = {}
    for i, n in enumerate(names):
        k = int(obj[i].argmax())
        j = int(act[i, k].argmax())
        result[n] = dict(
            p=float(scene[i]),
            pooled=float(pooled[i]),
            obj=OBJS[k],
            obj_p=float(obj[i, k]),
            act=ACTS[j],
            act_p=float(act[i, k, j]),
        )
    save(OUT / (split + "_predictions.json"), result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "test"))
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if args.mode == "test":
        assert (OUT / "frozen_selection.json").exists()
        predict("test")
        return
    data = base.v.load_rows(base.ROOT / "data")
    fit(data["train"])
    pred = predict("val")
    prior = base.HISTORY
    cal = [
        r
        for r in data["val"]
        if base.calibration(r["name"])
        and not r["changed"]
        and base.normalize(read(prior / (r["name"] + ".json"))["captions"][0]) in base.STABLE
    ]
    limits = {
        key: max(
            0.5, float(np.quantile([pred[r["name"]][key] for r in cal], 0.99, method="higher"))
        )
        for key in ("pooled", "p")
    }
    save(
        OUT / "router.json",
        dict(
            thresholds=limits,
            n_correct_stable_calibration=len(cal),
            min_obj_p=0.55,
            min_act_p=0.55,
            rule="99th percentile of correct stable calibration predictions, floor 0.5",
        ),
    )
    print("frozen routes", limits, flush=True)


if __name__ == "__main__":
    main()
