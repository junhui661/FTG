import argparse
import json
import math
import random
import time

import torch
from runners.captioning.grounding.data import load_rows, sample
from runners.captioning.grounding.train import minibatch, save_json, save_weights
from runners.captioning.qwen.model import Captioner, W
from utils.paths import stage

ROOT = stage("qwen")
DATA = W / "grounding/data"
SEED = 42
EPOCHS = 5
BATCH = 2
ACCUM = 4


def weights(net):
    return {n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad}


def restore(net, ck):
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    assert params.keys() == ck.keys()
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(ck[n])


def smoke(net, rows, out):

    batch = []
    from runners.captioning.grounding.data import evidence
    from runners.captioning.qwen.model import CLASSES

    for r in rows["train"]:
        if not r["changed"]:
            continue
        pair, mask = sample(r)
        for t in r["captions"]:
            if evidence(t, mask, CLASSES)[0]:
                batch.append((pair, mask, t))
                break
        if len(batch) == BATCH:
            break
    t = time.monotonic()
    loss, stats = net.objective(batch, auxiliary=True, contrast=True, seed=42)
    assert stats["loc"] > 0 and stats["fact"] > 0 and stats["contrast_pairs"] == 1
    loss.backward()
    norms = {}
    for key in ("adapter.residual", "adapter.segment", "q_proj.up", "in_proj_qkv.up"):
        vals = [
            p.grad.norm().item()
            for n, p in net.named_parameters()
            if key in n and p.grad is not None
        ]
        norms[key] = sum(vals)
        assert vals and math.isfinite(norms[key]) and norms[key] > 0, (key, norms)
    train_seconds = time.monotonic() - t
    t = time.monotonic()
    outtext = net.generate_text([b[0] for b in batch])
    assert all(outtext), outtext
    save_json(
        out,
        dict(
            **stats,
            gradient_norms=norms,
            train_batch_seconds=train_seconds,
            decode_seconds=time.monotonic() - t,
            text=outtext,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


@torch.no_grad()
def validate(net, rows):
    total = 0.0
    for start in range(0, len(rows), BATCH):
        ix = list(range(start, min(start + BATCH, len(rows))))
        _, s = net.objective(minibatch(rows, ix, 0))
        total += s["caption"] * len(ix)
    return total / len(rows)


def fit(net, rows, out, arm):
    params = dict((n, p) for n, p in net.named_parameters() if p.requires_grad)
    optim = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in params.items() if not n.startswith("adapter.")],
                "lr": 1.5e-4,
            },
            {"params": [p for n, p in params.items() if n.startswith("adapter.")], "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    next_epoch = next_step = 0
    best = float("inf")
    config = dict(arm=arm, batch=BATCH, accum=ACCUM, epochs=EPOCHS, seed=SEED)
    if (out / "last.pt").is_file():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        assert ck["config"] == config
        restore(net, ck["weights"])
        optim.load_state_dict(ck["optim"])
        next_epoch, next_step, best = ck["epoch"], ck["step"], ck["best"]

    def save(epoch, step):
        save_weights(
            out / "last.pt",
            dict(
                weights=weights(net),
                optim=optim.state_dict(),
                epoch=epoch,
                step=step,
                best=best,
                config=config,
            ),
        )

    count = len(rows["train"])
    steps = math.ceil(count / BATCH)
    wall = time.monotonic()
    seen = 0
    for epoch in range(next_epoch, EPOCHS):
        order = list(range(count))
        random.Random(SEED + epoch).shuffle(order)
        for i in range(next_step if epoch == next_epoch else 0, steps):
            ix = order[i * BATCH : (i + 1) * BATCH]
            t = epoch * steps + i
            loss, stats = net.objective(
                minibatch(rows["train"], ix, epoch), arm == "grounded", t % 4 == 0, 8191 + t
            )
            assert torch.isfinite(loss), stats
            (loss / min(ACCUM, steps - (i // ACCUM) * ACCUM)).backward()
            if (i + 1) % ACCUM == 0 or i + 1 == steps:
                torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
                optim.step()
                optim.zero_grad(set_to_none=True)
                if (i + 1) % 400 == 0:
                    save(epoch, i + 1)
            seen += 1
            if i < 5 or (i + 1) % 25 == 0:
                status = dict(
                    **config,
                    epoch=epoch + 1,
                    step=i + 1,
                    steps_per_epoch=steps,
                    sec_per_batch=(time.monotonic() - wall) / seen,
                    trainable=sum(p.numel() for p in params.values()),
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    **stats,
                )
                save_json(out / "progress.json", status)
                print(json.dumps(status), flush=True)
        val = validate(net, rows["val"])
        if val < best:
            best = val
            save_weights(
                out / "best.pt",
                dict(weights=weights(net), config=config, epoch=epoch + 1, val=best),
            )
        save(epoch + 1, 0)
        print("validation", epoch + 1, val, flush=True)
    save_json(out / "complete.json", dict(**config, best_val=best))


def predict(net, rows, out):
    import hashlib

    ckfile = out / "best.pt"
    ck = torch.load(ckfile, map_location="cpu", weights_only=True)
    restore(net, ck["weights"])
    dest = out / ("pred_" + hashlib.sha256(ckfile.read_bytes()).hexdigest()[:16])
    dest.mkdir(exist_ok=True)
    for i in range(0, len(rows), 4):
        batch = [r for r in rows[i : i + 4] if not (dest / (r["name"] + ".json")).exists()]
        if not batch:
            continue
        t = time.monotonic()
        texts = net.generate_text([sample(r)[0] for r in batch])
        sec = (time.monotonic() - t) / len(batch)
        for r, s in zip(batch, texts, strict=True):
            save_json(
                dest / (r["name"] + ".json"),
                dict(
                    name=r["name"],
                    refs=r["captions"],
                    text=s,
                    changed=r["changed"],
                    seconds=sec,
                    bench="LEVIR",
                ),
            )
    assert len(list(dest.glob("*.json"))) == len(rows) == 1929
    save_json(out / "predicted.json", dict(folder=dest.name, n=len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke", "train", "predict"))
    p.add_argument("arm", choices=("baseline", "adapter_only", "grounded"))
    args = p.parse_args()
    torch.manual_seed(SEED)
    rows = load_rows(DATA)
    net = Captioner(args.arm)
    out = ROOT / args.arm
    out.mkdir(exist_ok=True)
    if args.action == "smoke":
        smoke(net, rows, ROOT / "smoke.json")
    elif args.action == "train":
        fit(net, rows, out, args.arm)
    else:
        predict(net, rows["test"], out)
