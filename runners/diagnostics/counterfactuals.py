"""GSM8K development diagnostic."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from models import policies as adas
from models import tokens as decode
from models.decoding import llada_generate
from preprocess.language import convert
from utils.language import dev_indices, load_model, prompt_ids, ram_guard, score_gsm8k

BLOCK, GEN, HOLD = 32, 256, 2
GAMMA, TAU = 10, 0.8


def propose_groups(conf, pred, masked, cur, selected, special):
    effective = torch.where(masked, pred, cur)
    duplicate = torch.zeros_like(masked)
    duplicate[1:] |= effective[1:] == effective[:-1]
    duplicate[:-1] |= effective[1:] == effective[:-1]
    numeric = decode.NUM_MASK[pred]
    valid = selected & ~torch.isin(pred, special)
    fragile = (valid & (numeric | duplicate) & (conf < TAU)).nonzero().flatten().tolist()
    if not fragile:
        return None

    scores = conf.tolist()
    groups = [[p for p in fragile if start <= p < start + 5] for start in fragile]
    groups = [g for g in groups if len(g) < int(selected.sum())]
    if not groups:
        return None
    group = min(groups, key=lambda g: (-len(g), sum(scores[p] for p in g) / len(g), g[0]))
    low = sorted(valid.nonzero().flatten().tolist(), key=lambda p: (scores[p], p))[: len(group)]
    return dict(
        fragile=group,
        low=sorted(low),
        conf=[scores[p] for p in group],
        token=pred[group].tolist(),
        digit=numeric[group].tolist(),
        duplicate=duplicate[group].tolist(),
        low_conf=[scores[p] for p in sorted(low)],
    )


def replay(model, fork, prompt_len, trace, start, held, mask, shift, expected=None):
    x = fork.clone()
    first_block = trace[start]["block"]
    debt = 0
    calls = 0
    for t in range(start, len(trace)):
        step = trace[t]
        offset = prompt_len + BLOCK * step["block"]
        cur = x[0, offset : offset + BLOCK]
        masked = cur == mask
        assert masked.any(), "attempted to charge a completed block"
        a = offset - int(shift)
        logits = model(x).logits[0, a : a + BLOCK].float()
        conf, pred = logits.softmax(-1).max(-1)
        calls += 1
        ranking = torch.argsort(
            conf.masked_fill(~masked, -torch.inf), descending=True, stable=True
        )[: int(masked.sum())].tolist()
        quota = len(step["pos"])
        if t == start:
            assert sorted(ranking[:quota]) == sorted(step["pos"])
            assert set(held).issubset(step["pos"])
            chosen = [p for p in ranking[:quota] if p not in held]
        elif held and t < start + HOLD:
            assert step["block"] == first_block
            chosen = [p for p in ranking if p not in held][:quota]
        else:
            chosen = ranking[: quota + debt]
        debt += quota - len(chosen)
        cur[chosen] = pred[chosen]
        if held and t < start + HOLD:
            assert all(int(cur[p]) == mask for p in held)
        if t == len(trace) - 1 or trace[t + 1]["block"] != step["block"]:
            assert debt == 0 and not (cur == mask).any()
        if expected is not None:
            assert sorted(chosen) == sorted(step["pos"])
            assert cur[step["pos"]].tolist() == step["tok"], "unmodified replay diverged"
    assert calls == len(trace) - start
    if expected is not None:
        assert torch.equal(x, expected)
    return x, calls


def run_question(model, tok, problem, idx, model_name, special, verify):
    pid = prompt_ids(tok, problem["q"])
    plen = pid.shape[1]
    shift = model_name == "dream7b"
    mask, eos = (151666, {151643, 151645}) if shift else (126336, {126081, 126348})
    eb = adas.entropy_bound(GAMMA)
    offers = []

    def record(conf, ent, masked, pred, cur):
        selected = eb(conf, ent, masked, pred)
        offers.append(propose_groups(conf, pred, masked, cur, selected, special))
        return selected

    ref, nfe, trace = llada_generate(
        model, pid, GEN, BLOCK, record, mask, [-1], trace=True, shift=shift
    )
    assert len(offers) == len(trace) == nfe

    def evaluate(x):
        ids = x[0, plen:].tolist()
        end = next((j for j, v in enumerate(ids) if v in eos), GEN)
        text = tok.decode(ids[:end], skip_special_tokens=True)
        last_block = min(end, GEN - 1) // BLOCK
        return dict(
            ok=bool(score_gsm8k(text, problem["gold"])),
            text=text,
            end=end,
            native_stop_nfe=sum(s["block"] <= last_block for s in trace),
        )

    base = evaluate(ref)
    candidates = [
        t
        for t, offer in enumerate(offers)
        if offer
        and t + HOLD < nfe
        and trace[t]["block"] <= min(base["end"], GEN - 1) // BLOCK
        and trace[t + HOLD]["block"] == trace[t]["block"]
    ]

    rng = random.Random(6151 + idx)
    rng.shuffle(candidates)
    candidates.sort(key=lambda t: len(offers[t]["fragile"]) == 1)
    selected = candidates[:2]
    x = torch.full_like(ref, mask)
    x[:, :plen] = pid
    trials = {}
    for t, step in enumerate(trace):
        if t in selected:
            offer = offers[t]
            if verify:
                replay(model, x, plen, trace, t, [], mask, shift, expected=ref)
            arms = {}
            for name in ("fragile", "low"):
                if name == "low" and offer["low"] == offer["fragile"]:
                    arms[name] = arms["fragile"].copy()
                    continue
                out, calls = replay(model, x, plen, trace, t, offer[name], mask, shift)
                arms[name] = dict(**evaluate(out), suffix_nfe=calls)
            trials[t] = dict(
                step=t, block=step["block"], group=offer, base_suffix_nfe=nfe - t, **arms
            )
        offset = plen + BLOCK * step["block"]
        x[0, [offset + p for p in step["pos"]]] = torch.tensor(step["tok"], device=x.device)
    assert torch.equal(x, ref)
    return dict(
        i=idx,
        gold=problem["gold"],
        base=base,
        full_nfe=nfe,
        candidates=len(candidates),
        multi_candidates=sum(len(offers[t]["fragile"]) > 1 for t in candidates),
        replay_verified=bool(verify and selected),
        trials=[trials[t] for t in selected],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["llada8b", "dream7b"], required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    raw = args.train.read_bytes()
    data = [json.loads(l) for l in raw.splitlines()]

    assert len(data) == 7473
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        version=1,
        model=args.model,
        dataset="GSM8K official train",
        data_sha256=hashlib.sha256(raw).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        block=BLOCK,
        gen=GEN,
        gamma=GAMMA,
        tau=TAU,
        hold=HOLD,
        pool="first 200 of original sorted dev_indices(500); first state primary",
        quota="native EB quotas, repay held commits on release; score at own EOS",
    )
    meta_path = args.out / "protocol.json"
    if meta_path.exists():
        assert json.loads(meta_path.read_text()) == meta, "incompatible resume"
    else:
        meta_path.write_text(json.dumps(meta, indent=2))
    assert 1 <= args.limit <= 200
    ids = dev_indices(len(data))[: args.limit]
    model, tok = load_model(args.model)
    decode.set_num_mask(tok, getattr(model.config, "vocab_size", None))
    special = torch.tensor(tok.all_special_ids, device="cuda")
    verified = sum(json.loads(p.read_text())["replay_verified"] for p in args.out.glob("q*.json"))
    for idx in ids:
        path = args.out / f"q{idx:05}.json"
        if path.exists():
            continue
        ram_guard()
        t0 = time.monotonic()
        r = data[idx]
        it = convert("gsm8k", r)
        with torch.inference_mode():
            rec = run_question(model, tok, it, idx, args.model, special, verified < 2)
        verified += rec["replay_verified"]
        rec["seconds"] = round(time.monotonic() - t0, 3)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(rec))
        os.replace(temp, path)
        print(
            f"i={idx} states={len(rec['trials'])} replay={rec['replay_verified']} "
            f"nfe={rec['full_nfe']} sec={rec['seconds']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
