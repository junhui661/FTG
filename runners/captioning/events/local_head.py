import argparse
import time

import torch
from runners.captioning.crossfit.crossfit import HERE as CROSSFIT
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.events.tiles import BOXES, EDGE, ROOT, load_features
from runners.captioning.facts.features import base, read, save, torch_save
from runners.captioning.facts.verifier import ACTS, OBJS, target
from torch import nn
from torch.nn import functional as F

FOLDS = 3
EPOCHS = 10
BATCH = 64


class EventHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(387, 48, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
        )
        self.seg = nn.Conv2d(48, 3, 1)
        self.readout = nn.Sequential(nn.Linear(96, 64), nn.LayerNorm(64), nn.GELU())
        self.tile = nn.Linear(64, 2)
        self.scene = nn.Sequential(
            nn.Linear(128, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(0.1), nn.Linear(80, 9)
        )

    def forward(self, x):
        batch = len(x)
        a, b, s = x.flatten(0, 1).float().split([96, 96, 3], 1)
        h = self.map(torch.cat((a, b, b - a, (b - a).abs(), s), 1))
        seg = self.seg(h)
        h = h.flatten(2)
        region = self.readout(torch.cat((h.mean(-1), h.topk(5).values.mean(-1)), 1)).reshape(
            batch, 4, 64
        )
        scene = self.scene(torch.cat((region.max(1).values, region.mean(1)), 1))
        return scene, self.tile(region), seg.reshape(batch, 4, 3, 14, 14)


def training_labels(rows):
    scene = []
    objects = []
    actions = []
    tiles = []
    seg = []
    weights = []
    for r in rows:
        raw = torch.from_numpy(base.array(r["paths"][2], "RGB")[:, :, 0].copy())
        label = torch.where(raw == 255, 2, (raw == 128).long())
        masks = torch.stack([label[y : y + EDGE, x : x + EDGE] for y, x in BOXES])
        tiles.append(torch.stack([(masks == i).flatten(1).any(1) for i in (1, 2)], 1))
        objects.append([(label == i).any().item() for i in (1, 2)])
        seg.append(
            F.adaptive_avg_pool2d(F.one_hot(masks, 3).permute(0, 3, 1, 2).float(), (14, 14)).half()
        )
        scene.append(r["changed"])
        act = [-100, -100]
        fact = target(r)
        if fact:
            act[OBJS.index(fact[0])] = ACTS.index(fact[1])
        actions.append(act)
        stable = (
            base.normalize(read(CROSSFIT / "train_pairs" / (r["name"] + ".json"))["original"])
            in base.STABLE
        )
        weights.append(3.0 if stable and r["changed"] else (1.5 if stable else 1.0))
    return [
        t.cuda()
        for t in (
            torch.tensor(scene).float(),
            torch.tensor(objects).float(),
            torch.tensor(actions),
            torch.stack(tiles).float(),
            torch.stack(seg),
            torch.tensor(weights),
        )
    ]


def objective(pred, y, obj, act, tile, seg, weight):
    scene, regions, maps = pred
    present = F.binary_cross_entropy_with_logits(scene[:, 0], y, reduction="none")
    l = (weight * present).sum() / weight.sum()
    l += 0.45 * F.binary_cross_entropy_with_logits(scene[:, 1:3], obj)
    l += 0.6 * F.binary_cross_entropy_with_logits(regions, tile)
    ok = act != -100
    if ok.any():
        l += 0.25 * F.cross_entropy(scene[:, 3:].reshape(-1, 2, 3)[ok], act[ok])
    m = seg * maps.new_tensor([0.25, 2.0, 2.0])[None, None, :, None, None]
    return l - 0.6 * (m * maps.log_softmax(2)).sum() / m.sum().clamp_min(1.0)


def predict(model, x, idx, names):
    res = {}
    model.eval()
    with torch.inference_mode():
        for group in idx.split(BATCH):
            if not len(group):
                continue
            h, region, _ = model(x[group])
            p = h[:, 0].sigmoid().tolist()
            obj = h[:, 1:3].sigmoid().tolist()
            action = h[:, 3:].reshape(-1, 2, 3).softmax(-1).tolist()
            reg = region.sigmoid().tolist()
            for i, j in enumerate(group.tolist()):
                res[names[j]] = dict(p=p[i], obj=obj[i], action=action[i], regions=reg[i])
    return res


def main(split):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    names, low, high = load_features(split)
    fold = torch.tensor([bucket(n, "fresh-event-fold", FOLDS) for n in names], device="cuda")
    result = {n: {} for n in names}
    if split == "train":
        by = {r["name"]: r for r in base.v.load_rows(base.ROOT / "data")["train"]}
        y = training_labels([by[n] for n in names])
    for kind, data in (("coarse", low), ("zoom", high)):
        x = data.cuda()
        for f in range(FOLDS):
            path = ROOT / f"{kind}_{f}.pt"
            torch.manual_seed(5701 + f)
            model = EventHead().cuda()
            if split == "train" and not path.exists():
                opt = torch.optim.AdamW(model.parameters(), lr=0.00065, weight_decay=0.02)
                ix = (fold != f).nonzero().flatten()
                start = time.monotonic()
                for ep in range(EPOCHS):
                    model.train()
                    for ids in ix[torch.randperm(len(ix), device="cuda")].split(BATCH):
                        out = model(x[ids])
                        l = objective(out, *(t[ids] for t in y))
                        opt.zero_grad(set_to_none=True)
                        l.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    save(
                        ROOT / "training_progress.json",
                        dict(
                            head=kind,
                            fold=f + 1,
                            folds=FOLDS,
                            epoch=ep + 1,
                            epochs=EPOCHS,
                            elapsed_in_fold=time.monotonic() - start,
                        ),
                    )
                torch_save(path, {k: v.detach().cpu() for k, v in model.state_dict().items()})
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            pred = predict(model, x, (fold == f).nonzero().flatten(), names)
            for n, value in pred.items():
                result[n][kind] = value
        del x
    assert all(set(v) == {"coarse", "zoom"} for v in result.values())
    save(ROOT / f"{split}_events.json", result)
    print(split, "event predictions", len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "cal", "val", "test"))
    main(p.parse_args().split)
