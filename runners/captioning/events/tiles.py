"""Encode four overlapping, higher-resolution RGB pairs. Use labels only for training."""

import argparse
import time

import torch
from runners.captioning.crossfit.crossfit import HERE as CROSSFIT
from runners.captioning.crossfit.paired import selected
from runners.captioning.facts.features import OUT as BASE
from runners.captioning.facts.features import (
    base,
    checkpoint,
    encode,
    read,
    save,
    torch_save,
)
from torch.nn import functional as F
from utils.paths import stage

ROOT = stage("events")
BOXES = ((0, 0), (0, 96), (96, 0), (96, 96))
EDGE = 160


def rows_for(split, data):
    rows = selected(split, data)
    if split == "train":
        return rows
    folder = CROSSFIT / (split + "_pairs")
    return [
        r
        for r in rows
        if base.normalize(read(folder / (r["name"] + ".json"))["original"]) in base.STABLE
    ]


def pooled_global(full):

    patches = []
    for y, x in BOXES:
        axis = (torch.arange(14, device=full.device) + 0.5) * EDGE / 14.0
        gy, gx = torch.meshgrid((y + axis) / 128.0 - 1, (x + axis) / 128.0 - 1, indexing="ij")
        grid = torch.stack((gx, gy), -1).expand(len(full), -1, -1, -1)
        patches.append(
            F.grid_sample(full.float(), grid, align_corners=False, padding_mode="border").half()
        )
    return torch.stack(patches, 1)


class Images(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return base.rgb(self.rows[index])


@torch.inference_mode()
def cache(split):
    torch.set_num_threads(3)
    rows = rows_for(split, base.v.load_rows(base.ROOT / "data"))
    folder = ROOT / "tiles"
    folder.mkdir(exist_ok=True)
    net = checkpoint()
    start = time.monotonic()
    filenames = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for off in range(0, len(rows), 128):
            sub = rows[off : off + 128]
            path = folder / f"{split}_{off:05}.pt"
            if not path.exists():
                tensors = []
                loader = torch.utils.data.DataLoader(Images(sub), batch_size=8, num_workers=0)
                for batch in loader:
                    parts = torch.stack(
                        [batch[:, :, :, y : y + EDGE, x : x + EDGE] for y, x in BOXES], 1
                    ).flatten(0, 1)

                    z = torch.cat([encode(net, b) for b in parts.split(16)])
                    tensors.append(z.reshape(len(batch), 4, *z.shape[1:]))
                torch_save(path, dict(names=[r["name"] for r in sub], x=torch.cat(tensors)))
            filenames.append(path.name)
            save(
                ROOT / f"{split}_tile_progress.json",
                dict(done=off + len(sub), n=len(rows), seconds=time.monotonic() - start),
            )
    save(folder / (split + ".json"), filenames)
    print(split, "RGB tiles cached", len(rows), flush=True)


def load_features(split):
    ds = "val" if split == "cal" else split
    full = {}
    for shard in read(BASE / "features" / (ds + ".json")):
        item = torch.load(BASE / "features" / shard, map_location="cpu", weights_only=True)
        full.update(zip(item["names"], item["features"].unbind()))
    names = []
    hi = []
    lo = []
    for shard in read(ROOT / "tiles" / (split + ".json")):
        item = torch.load(ROOT / "tiles" / shard, map_location="cpu", weights_only=True)
        names.extend(item["names"])
        hi.append(item["x"])
        lo.append(pooled_global(torch.stack([full[n] for n in item["names"]]).cuda()).cpu())
    return names, torch.cat(lo), torch.cat(hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "cal", "val", "test"))
    cache(p.parse_args().split)
