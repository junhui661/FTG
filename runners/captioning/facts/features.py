"""Cache RGB-only, ordered bi-temporal features from the frozen Grounded-SDAR."""

import argparse
import hashlib
import json
import time

import torch
from runners.captioning.evidence import visual_evidence as base
from utils.paths import stage

OUT = stage("facts")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    base.save_json(path, obj)


def torch_save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Pixels(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return base.rgb(self.rows[i])


def checkpoint():
    path = base.ROOT / "grounded/best.pt"
    meta = base.W / "calibration/protocol.json"
    if (
        meta.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() != base.read(meta)["checkpoint"]
    ):
        raise ValueError("Grounded checkpoint differs from the calibration metadata")
    net = base.v.GroundedSDAR(base.v.MODEL, "grounded")
    base.restore(net, torch.load(path, map_location="cpu", weights_only=True)["weights"])
    return net.eval()


def encode(net, pairs):
    raw = net.vision(pairs)
    reduced = net.temporal.reduce(raw)
    _, seg = net.temporal(raw)
    before, after = reduced.unbind(1)
    return (
        torch.cat([before.permute(0, 3, 1, 2), after.permute(0, 3, 1, 2), seg], 1)
        .contiguous()
        .half()
        .cpu()
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+", choices=("train", "val", "test"))
    args = ap.parse_args()
    data = base.v.load_rows(base.ROOT / "data")
    net = checkpoint()
    cached = OUT / "features"
    cached.mkdir(exist_ok=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not (OUT / "vision_batch.json").exists():
            samples = torch.stack([base.rgb(r) for r in data["train"][:128]])
            encode(net, samples[:2])
            timing = []
            for bs in (16, 32, 48, 64, 96, 128):
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.monotonic()
                    for part in samples.split(bs):
                        encode(net, part)
                    timing.append(
                        dict(
                            batch=bs,
                            rate=len(samples) / (time.monotonic() - t),
                            gib=torch.cuda.max_memory_reserved() / 2**30,
                        )
                    )
                    print("batch", timing[-1], flush=True)
                except torch.cuda.OutOfMemoryError:
                    break
            torch.cuda.empty_cache()
            save(
                OUT / "vision_batch.json",
                dict(selected=max(timing, key=lambda x: x["rate"])["batch"], trials=timing),
            )
        size = read(OUT / "vision_batch.json")["selected"]
        for split in args.splits:
            rows = data[split]
            shards = []
            start = time.monotonic()
            for offset in range(0, len(rows), 256):
                path = cached / f"{split}_{offset:05}.pt"
                subset = rows[offset : offset + 256]
                if not path.exists():
                    parts = []
                    loader = torch.utils.data.DataLoader(
                        Pixels(subset), batch_size=size, num_workers=2
                    )
                    for pairs in loader:
                        try:
                            parts.append(encode(net, pairs))
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            parts.extend(encode(net, p) for p in pairs.split(max(1, size // 2)))
                    torch_save(
                        path, dict(names=[r["name"] for r in subset], features=torch.cat(parts))
                    )
                shards.append(path.name)
                save(
                    OUT / f"features_{split}_progress.json",
                    dict(
                        done=min(offset + 256, len(rows)),
                        total=len(rows),
                        batch=size,
                        elapsed_s=time.monotonic() - start,
                    ),
                )
            save(cached / f"{split}.json", shards)


if __name__ == "__main__":
    main()
