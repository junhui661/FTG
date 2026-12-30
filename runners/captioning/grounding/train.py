import argparse
import json
import math
import random
import time
from datetime import datetime, timedelta, timezone

import torch
import torch.nn.functional as F
from runners.captioning.grounding.data import (
    background_mask,
    evidence,
    identify_classes,
    load_rows,
    sample,
)
from runners.captioning.grounding.sdar import (
    BLOCK,
    EOS,
    MASK,
    GroundedSDAR,
    segmentation_loss,
)
from utils.paths import CAPTIONS, CHECKPOINTS, stage

W = CAPTIONS
ROOT = stage("grounding")
MODEL = CHECKPOINTS / "SDAR-VL-Instruct-4B"
TZ = timezone(timedelta(hours=8))
SEED = 42


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_weights(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def offsets(tok, text):
    if tok.is_fast:
        x = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(x.input_ids), list(x.offset_mapping)
    ids = tok.encode(text, add_special_tokens=False)
    ends = [0] + [
        len(tok.decode(ids[: i + 1], clean_up_tokenization_spaces=False)) for i in range(len(ids))
    ]
    return ids, list(zip(ends[:-1], ends[1:]))


def corrupt(net, text, rng, spans):
    ids, off = offsets(net.tok, text)
    fact = {j for j, (lo, hi) in enumerate(off) if any(lo < b and hi > a for a, b in spans)}
    ids.append(EOS[0])
    prefix = net.prefix.tolist()
    n = len(prefix)
    possible = sorted({(n + j) // BLOCK for j in range(len(ids))})
    focus = bool(fact) and rng.random() < 0.7
    block = rng.choice(sorted({(n + j) // BLOCK for j in fact}) if focus else possible)
    active = [j for j in range(len(ids)) if (n + j) // BLOCK == block]
    rate = rng.uniform(0.15, 1.0)
    selected = {j for j in active if rng.random() < rate}
    if focus:
        selected.update(j for j in active if j in fact)
    if not selected:
        selected.add(rng.choice(active))
    length = (block + 1) * BLOCK
    noisy = (prefix + ids + [MASK] * BLOCK)[:length]
    target = [-100] * length
    grounded = [False] * length
    for j in selected:
        noisy[n + j] = MASK
        target[n + j] = ids[j]
        grounded[n + j] = j in fact
    return noisy, target, grounded


def pack(examples, device):
    length = max(len(x[0]) for x in examples)
    tensors = []
    for i, pad in enumerate((MASK, -100, False)):
        tensors.append(
            torch.tensor([x[i] + [pad] * (length - len(x[i])) for x in examples], device=device)
        )
    return tensors


def compute(net, batch, class_ids, seed, grounded, contrast=False):
    pairs, masks, captions = zip(*batch)
    pairs = torch.stack(pairs)
    masks = torch.stack(masks)
    rng = random.Random(seed)
    samples = []
    ablation = None
    for i, (mask, text) in enumerate(zip(masks, captions)):
        spans, region = evidence(text, mask, class_ids) if grounded else ([], None)
        samples.append(corrupt(net, text, rng, spans))
        if contrast and ablation is None and region is not None and any(samples[-1][2]):
            bg = background_mask(region, mask, rng)
            if bg is not None:
                ablation = (i, region, bg)
    ids, targets, facts = pack(samples, net.device)
    active = targets != -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        vis, seg = net.visual_prefix(pairs)
        logits = net.denoise(ids, vis, active)
        losses = F.cross_entropy(logits, targets[active], reduction="none")
        caption = losses.mean()
        fact = losses[facts[active]].mean() if facts.any() else caption.new_zeros(())
        loc = segmentation_loss(seg, masks) if grounded else caption.new_zeros(())
        rank = caption.new_zeros(())
        gap = None
        if ablation is not None:
            i, fg, bg = ablation
            occluded = pairs[i : i + 1].repeat(2, 1, 1, 1, 1)

            for j, hide in enumerate((fg, bg)):
                occluded[j].masked_fill_(hide[None, None], 127)
            altered, _ = net.visual_prefix(occluded)
            sel = facts[i : i + 1].repeat(2, 1)
            alt_logits = net.denoise(ids[i : i + 1].repeat(2, 1), altered, sel)
            labels = targets[i, facts[i]].repeat(2)
            nll = F.cross_entropy(alt_logits, labels, reduction="none").reshape(2, -1).mean(1)
            gap = nll[0] - nll[1]
            rank = F.relu(0.2 - gap)
        loss = caption + 0.3 * loc + 0.35 * fact + 0.2 * rank
    stats = {
        "caption": caption.item(),
        "loc": loc.item(),
        "fact": fact.item(),
        "rank": rank.item(),
        "fact_tokens": int(facts.sum()),
        "gap": float(gap.detach()) if gap is not None else None,
    }
    return loss, stats


def minibatch(rows, indices, epoch):
    result = []
    for i in indices:
        row = rows[i]
        pair, mask = sample(row)
        result.append((pair, mask, row["captions"][(i + epoch) % 5]))
    return result


@torch.no_grad()
def validate(net, rows, ids, batch):
    total = 0.0
    for i in range(0, len(rows), batch):
        ix = list(range(i, min(i + batch, len(rows))))
        _, stat = compute(net, minibatch(rows, ix, 0), ids, 98413 + i, False)
        total += len(ix) * stat["caption"]
    return total / len(rows)


def copied(net):
    return {n: p.detach().cpu() for n, p in net.trainable().items()}


def restore(net, state):
    params = net.trainable()
    assert params.keys() == state.keys()
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state[name])


def smoke(net):
    from third_party.sdar.generate import block_diffusion_generate

    gen = torch.Generator().manual_seed(42)
    pair = torch.randint(0, 256, (2, 3, 256, 256), generator=gen, dtype=torch.uint8)
    mask = torch.zeros(256, 256, dtype=torch.long)
    mask[54:117, 81:185] = 2
    pair[1, :, 54:117, 81:185] = 205
    batch = [(pair, mask, "A new building was constructed.")]
    for seed in range(12):
        loss, stat = compute(net, batch, {"building": 2, "road": 1}, seed, True, True)
        if stat["gap"] is not None:
            break
    assert stat["gap"] is not None and stat["fact_tokens"] and stat["loc"] > 0
    loss.backward()
    grads = {
        k: sum(
            float(v.grad.norm())
            for n, v in net.trainable().items()
            if k in n and v.grad is not None
        )
        for k in ("temporal.residual", "temporal.segment", "q_proj.up", "v_proj.up")
    }
    assert all(math.isfinite(v) and v > 0 for v in grads.values()), grads
    output = net.caption(pair, block_diffusion_generate)
    print(
        json.dumps(
            dict(
                loss=loss.item(),
                components=stat,
                gradient_norms=grads,
                decode=output,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        ),
        flush=True,
    )


def fit(net, arm, rows, ids, epochs, batch, accum):
    out = ROOT / arm
    out.mkdir(exist_ok=True)
    params = net.trainable()
    optim = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in params.items() if not n.startswith("temporal.")],
                "lr": 0.00015,
            },
            {"params": [p for n, p in params.items() if n.startswith("temporal.")], "lr": 0.0003},
        ],
        weight_decay=0.01,
    )
    count = len(rows["train"])
    steps = math.ceil(count / batch)
    last = out / "last.pt"
    start_epoch, start_step, best = 0, 0, float("inf")
    settings = dict(arm=arm, epochs=epochs, batch=batch, accum=accum, seed=SEED, class_ids=ids)
    if last.is_file():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["settings"] == settings
        restore(net, ck["weights"])
        optim.load_state_dict(ck["optim"])
        start_epoch, start_step, best = ck["epoch"], ck["step"], ck["best"]

    def checkpoint(e, i):
        save_weights(
            last,
            dict(
                weights=copied(net),
                optim=optim.state_dict(),
                epoch=e,
                step=i,
                best=best,
                settings=settings,
            ),
        )

    first = start_epoch * steps + start_step
    start = time.monotonic()
    generation_timing = []
    observed = {
        "batches": 0,
        "fact_batches": 0,
        "fact_tokens": 0,
        "occlusion_pairs": 0,
        "fg_hurts_more": 0,
    }
    for epoch in range(start_epoch, epochs):
        order = list(range(count))
        random.Random(SEED + epoch).shuffle(order)
        for step in range(start_step if epoch == start_epoch else 0, steps):
            t = epoch * steps + step
            ix = order[step * batch : (step + 1) * batch]
            loss, stat = compute(
                net,
                minibatch(rows["train"], ix, epoch),
                ids,
                8191 + t,
                arm == "grounded",
                t % 4 == 0,
            )
            assert torch.isfinite(loss), stat
            observed["batches"] += 1
            observed["fact_batches"] += int(stat["fact_tokens"] > 0)
            observed["fact_tokens"] += stat["fact_tokens"]
            if stat["gap"] is not None:
                observed["occlusion_pairs"] += 1
                observed["fg_hurts_more"] += int(stat["gap"] > 0)
            group = min(accum, steps - (step // accum) * accum)
            (loss / group).backward()
            if (step + 1) % accum == 0 or step + 1 == steps:
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
                optim.step()
                optim.zero_grad(set_to_none=True)
                if (step + 1) % 100 == 0:
                    checkpoint(epoch, step + 1)
            if epoch == 0 and step == 24:
                from third_party.sdar.generate import block_diffusion_generate

                for idx in (0, len(rows["train"]) * 3 // 4):
                    pair, _ = sample(rows["train"][idx])
                    begin = time.monotonic()
                    caption = net.caption(pair, block_diffusion_generate)
                    generation_timing.append(
                        dict(
                            seconds=time.monotonic() - begin,
                            tokens=len(net.tok.encode(caption, add_special_tokens=False)),
                        )
                    )
                save_json(out / "decode_timing.json", generation_timing)
            if step < 6 or (step + 1) % 25 == 0:
                sec = (time.monotonic() - start) / (t + 1 - first)
                metrics = dict(
                    arm=arm,
                    epoch=epoch + 1,
                    batch_done=step + 1,
                    batches_per_epoch=steps,
                    epochs=epochs,
                    trainable=sum(p.numel() for p in params.values()),
                    seconds_per_batch=round(sec, 3),
                    estimated_train_end_cn=(
                        datetime.now(TZ) + timedelta(seconds=(epochs * steps - t - 1) * sec)
                    ).isoformat(timespec="seconds"),
                    peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    since_resume=observed,
                    **stat,
                )
                save_json(out / "progress.json", metrics)
                print(json.dumps(metrics), flush=True)
        val = validate(net, rows["val"], ids, batch)
        if val < best:
            best = val
            save_weights(
                out / "best.pt",
                dict(weights=copied(net), settings=settings, epoch=epoch + 1, val=val),
            )
        checkpoint(epoch + 1, 0)
        print("validation", epoch + 1, val, flush=True)
    save_json(out / "complete.json", dict(best_val_nll=best, **settings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["baseline", "adapter_only", "grounded", "smoke"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(SEED)

    net = GroundedSDAR(MODEL, "grounded" if args.arm == "smoke" else args.arm)
    if args.arm == "smoke":
        smoke(net)
    else:
        rows = load_rows(ROOT / "data")
        class_ids, votes = identify_classes(rows["train"])
        save_json(
            ROOT / "dataset_audit.json",
            dict(sizes={s: len(x) for s, x in rows.items()}, ids=class_ids, train_votes=votes),
        )
        fit(net, args.arm, rows, class_ids, args.epochs, args.batch, args.accum)
