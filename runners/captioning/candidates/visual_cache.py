"""Preserve semantic context as well as localized change cues for caption generation."""

import argparse
import time

import torch
from runners.captioning.crossfit.paired import selected
from runners.captioning.facts.features import (
    Pixels,
    base,
    checkpoint,
    read,
    save,
    torch_save,
)
from torch.nn import functional as F
from utils.paths import stage

ROOT = stage("candidates")


def rows_for(split):
    rows = selected(split, base.v.load_rows(base.ROOT / "data"))
    return [r for r in rows if r["changed"]] if split == "train" else rows


def extract(net, pairs):
    raw = net.vision(pairs)
    pooled = F.adaptive_avg_pool2d(raw.flatten(0, 1).permute(0, 3, 1, 2), (8, 8))
    sem = pooled.reshape(len(raw), 2, pooled.shape[1], 8, 8)
    _, seg = net.temporal(raw)
    s = F.adaptive_avg_pool2d(seg.float().softmax(1), (8, 8))
    return (
        torch.cat((sem[:, 0], sem[:, 1], s), 1)
        .permute(0, 2, 3, 1)
        .reshape(len(raw), 64, -1)
        .cpu()
        .half()
    )


@torch.inference_mode()
def main(split):
    torch.set_num_threads(3)
    rows = rows_for(split)
    folder = ROOT / "features"
    folder.mkdir(exist_ok=True)
    net = checkpoint()
    paths = []
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(rows), 128):
            sub = rows[i : i + 128]
            path = folder / f"{split}_{i:05}.pt"
            if not path.exists():
                loader = torch.utils.data.DataLoader(Pixels(sub), batch_size=16, num_workers=0)
                torch_save(
                    path,
                    dict(
                        names=[r["name"] for r in sub],
                        x=torch.cat([extract(net, p) for p in loader]),
                    ),
                )
            paths.append(path.name)
            save(
                ROOT / f"{split}_cache_progress.json",
                dict(done=i + len(sub), total=len(rows), seconds=time.monotonic() - start),
            )
    save(folder / f"{split}.json", paths)
    print(split, len(rows), "visual features ready", flush=True)


def load_features(split):
    folder = ROOT / "features"
    shards = [
        torch.load(folder / s, map_location="cpu", weights_only=True)
        for s in read(folder / f"{split}.json")
    ]
    return [n for s in shards for n in s["names"]], torch.cat([s["x"] for s in shards]).cuda()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "cal", "val", "test"))
    main(p.parse_args().split)
