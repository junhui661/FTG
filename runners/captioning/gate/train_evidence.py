"""Train a caption verifier on cached bi-temporal features; hold out gate-fitting scenes."""

import argparse
import time

import numpy as np
import torch
from runners.captioning.candidates import caption_model as cm
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.paired import selected
from runners.captioning.events.tiles import BOXES, EDGE, load_features
from runners.captioning.facts.features import base, save, torch_save
from torch.nn import functional as F
from utils.paths import stage

OUT = stage("gate")
STABLE = "no change has occurred"


def log(folder, **values):
    save(folder / "progress.json", dict(at=time.time(), **values))
    print(values, flush=True)


def spatial_grid(x):

    b, tiles, channels = x.shape[:3]
    small = F.adaptive_avg_pool2d(x.flatten(0, 1).float(), (4, 4))
    return (
        small.reshape(b, 2, 2, channels, 4, 4)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(b, 64, channels)
        .half()
    )


def prepare(split):
    dest = OUT / f"{split}_visual.pt"
    if dest.exists():
        return
    names, low, high = load_features(split)

    def compress(x):
        return torch.cat([spatial_grid(batch.cuda()).cpu() for batch in x.split(128)])

    data = dict(names=names, coarse=compress(low), zoom=compress(high))
    if split == "train":
        rows = {r["name"]: r for r in selected(split, base.v.load_rows(base.ROOT / "data"))}
        masks = []
        for n in names:
            a = torch.from_numpy(base.array(rows[n]["paths"][2], "RGB")[:, :, 0].copy())
            labels = torch.where(a == 255, 2, (a == 128).long())
            m = F.one_hot(labels, 3).permute(2, 0, 1)
            tiles = torch.stack([m[:, y : y + EDGE, x : x + EDGE] for y, x in BOXES])
            masks.append(spatial_grid(tiles[None])[0])
        data["mask"] = torch.stack(masks)
    assert len(set(names)) == len(names) and data["zoom"].shape == data["coarse"].shape
    torch_save(dest, data)
    print("visual cache", split, data["zoom"].shape, flush=True)


def partition(names, fold):
    gate = [bucket(n, "local-caption-gate-fit", 5) == fold for n in names]
    valid = [not g and bucket(n, "local-caption-inner", 19) == 0 for n, g in zip(names, gate)]
    return tuple(
        np.flatnonzero(m) for m in (np.logical_not(np.logical_or(gate, valid)), valid, gate)
    )


def view(data, kind):
    if kind == "fusion":
        return (data["zoom"].float() * 0.65 + data["coarse"].float() * 0.35).half()
    return data[kind]


def run_name(kind, objective, seed, fold, refs=5):
    suffix = "" if refs == 5 else f"_r{refs}"
    return f"{kind}_{objective}_s{seed}_f{fold}{suffix}"


def train(kind, objective, seed, fold, batch_size=192, epochs=24, refs=5):
    folder = OUT / run_name(kind, objective, seed, fold, refs)
    folder.mkdir(exist_ok=True)
    if (folder / "trained.json").exists():
        return
    prepare("train")
    data = torch.load(OUT / "train_visual.pt", weights_only=True)
    names = data["names"]
    train_idx, valid_idx, gate_idx = partition(names, fold)
    rows = {r["name"]: r for r in selected("train", base.v.load_rows(base.ROOT / "data"))}
    ordered = [rows[n] for n in names]
    vocab = cm.get_vocab([ordered[i] for i in train_idx])
    seq = cm.tokenize(ordered, vocab)
    x = view(data, kind).cuda()
    masks = data["mask"].cuda()
    content = torch.zeros(len(vocab), dtype=torch.bool, device="cuda")
    for group in cm.groups(vocab):
        content[group] = True
    torch.manual_seed(seed)
    model = cm.Captioner(x.shape[-1], len(vocab)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.02)

    positive = torch.tensor([i for i in train_idx if ordered[i]["changed"]], device="cuda")
    negative = torch.tensor([i for i in train_idx if not ordered[i]["changed"]], device="cuda")

    ref_slots = torch.tensor(
        [
            sorted(range(5), key=lambda j: bucket(names[i], f"local-ref-{j}", 2**32))[:refs]
            for i in positive.tolist()
        ],
        device="cuda",
    )
    va = torch.tensor(valid_idx, device="cuda")
    checkpoint = folder / "best.pt"
    resume = folder / "resume.pt"
    best, best_epoch, first = float("inf"), 0, 1
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, best_epoch, first = state["best"], state["best_epoch"], state["epoch"] + 1
        torch.cuda.set_rng_state(state["gpu_rng"])
    start = time.monotonic()
    for ep in range(first, epochs + 1):
        tick = time.monotonic()
        slots = torch.arange(5, device="cuda") if refs == 5 else ref_slots
        units = torch.cat([(positive[:, None] * 5 + slots).flatten(), negative * 5 + (ep - 1) % 5])
        model.train()
        for batch in units[torch.randperm(len(units), device="cuda")].split(batch_size):
            ix = batch // 5
            words = seq[ix, batch % 5]
            loss = cm.loss(model, x[ix], words, masks[ix], content)
            if objective == "contrast":

                mem = model.encode(x[ix])
                left = model.decode(mem, words[:, :-1])
                wrong = model.decode(mem.roll(1, 0), words[:, :-1])
                targets = words[:, 1:]

                def token_score(logits):
                    val = logits.log_softmax(-1).gather(-1, targets[:, :, None]).squeeze(-1)
                    m = content[targets]
                    return (val * m).sum(-1) / m.sum(-1).clamp_min(1)

                use = content[targets].any(-1) & ix.ne(ix.roll(1))
                loss = loss + 0.18 * (
                    F.relu(0.20 - token_score(left) + token_score(wrong)) * use
                ).sum() / use.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        v = float(cm.validation(model, x, seq, va))
        if not np.isfinite(v):
            raise FloatingPointError("nonfinite inner validation loss")
        if v < best - 0.002:
            best, best_epoch = v, ep
            torch_save(checkpoint, dict(model=model.state_dict(), vocab=vocab, dim=x.shape[-1]))
        log(
            folder,
            stage="training",
            epoch=ep,
            inner_nll=v,
            best_epoch=best_epoch,
            seconds_epoch=round(time.monotonic() - tick, 2),
            batch=batch_size,
            gate_holdout=len(gate_idx),
            peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        torch_save(
            resume,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                gpu_rng=torch.cuda.get_rng_state(),
                epoch=ep,
                best=best,
                best_epoch=best_epoch,
            ),
        )
        if ep - best_epoch >= 4:
            break
    save(
        folder / "trained.json",
        dict(
            best_epoch=best_epoch,
            epochs=ep if first <= epochs else first - 1,
            inner_nll=best,
            train_scenes=len(train_idx),
            gate_holdout=len(gate_idx),
            seconds=time.monotonic() - start,
        ),
    )
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "train"])
    p.add_argument("--kind", choices=["coarse", "zoom", "fusion"], default="zoom")
    p.add_argument("--objective", choices=["caption", "contrast"], default="caption")
    p.add_argument("--seed", type=int, default=1987)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--refs", type=int, choices=[1, 3, 5], default=5)
    a = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    if a.stage == "prepare":
        for split in ("train", "cal", "val", "test"):
            prepare(split)
    else:
        train(a.kind, a.objective, a.seed, a.fold, a.batch, refs=a.refs)
