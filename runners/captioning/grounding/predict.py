"""Generate a caption for a new registered image pair using a trained checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from runners.captioning.grounding.sdar import GroundedSDAR
from runners.captioning.grounding.train import MODEL, restore

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--mask-out", type=Path)
    args = parser.parse_args()

    from third_party.sdar.generate import block_diffusion_generate

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net = GroundedSDAR(MODEL, state["settings"]["arm"])
    restore(net, state["weights"])
    pair = []
    for p in (args.before, args.after):
        with Image.open(p) as im:
            pair.append(torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1))
    if pair[0].shape != pair[1].shape:
        parser.error("Before and after must use the same spatial grid.")
    torch.manual_seed(42)
    text, mask = net.caption(torch.stack(pair), block_diffusion_generate, return_seg=True)
    print(text)
    if args.mask_out and mask is not None:
        Image.fromarray(np.array([0, 128, 255], dtype=np.uint8)[mask]).save(args.mask_out)
