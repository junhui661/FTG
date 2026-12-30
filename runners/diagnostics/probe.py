import argparse
import json
import keyword
import math
import os
import random
import re
import time

import torch
import torch.nn.functional as F
from models import policies as adas
from models import tokens as decode
from models.decoding import llada_generate
from utils import tasks
from utils.language import (
    ROOT,
    dev_indices,
    gsm8k,
    load_model,
    prompt_ids,
    ram_guard,
    score_gsm8k,
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--task", default="gsm8ktrain")
ap.add_argument("--mode", default="cons", choices=["cons", "calib"])
ap.add_argument("--gamma", type=float, default=1.0)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--per", type=int, default=2)
ap.add_argument("--gen", type=int, default=None)
ap.add_argument("--block", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chunk", type=int, default=8)
a = ap.parse_args()
if a.limit is None:
    a.limit = 150 if a.mode == "cons" else 100
gen = a.gen or (256 if a.task.startswith("gsm8k") else 512)
pre = "consistency" if a.mode == "cons" else "calibration"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
outp = f"{ROOT}/results/{pre}_{a.task}_{a.model}_g{a.gamma:g}.jsonl"
done = {json.loads(l)["i"] for l in open(outp, encoding="utf-8")} if os.path.exists(outp) else set()

if a.model.startswith("dream"):
    MASK, STOP, SHIFT = 151666, [151643, 151645], True
else:
    MASK, STOP, SHIFT = 126336, [126081, 126348], False

if a.task.startswith("gsm8k"):
    data = gsm8k("train" if a.task == "gsm8ktrain" else "test")
    idx = dev_indices(len(data))[: a.limit]
    score = lambda text, it: bool(score_gsm8k(text, it["gold"]))
else:
    data, scorer = tasks.load_task(a.task)
    idx = list(range(len(data)))[: a.limit]
    score = lambda text, it: bool(scorer(text, it))

m, tok = load_model(a.model)
decode.set_num_mask(tok, getattr(m.config, "vocab_size", None))
pol = adas.entropy_bound(a.gamma)
rng = random.Random(a.seed)
stop_t = torch.tensor(STOP, device="cuda")
special = set(tok.all_special_ids) | set(STOP) | {MASK}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
KW = set(keyword.kwlist) | {"True", "False", "None", "self"}


def answer(text):
    if a.task.startswith("gsm8k"):
        b = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if b:
            return b[-1].strip().replace(",", "")
        n = _NUM.findall(text.replace(",", ""))
        return n[-1] if n else None
    b = tasks.last_boxed(text)
    return None if b is None else tasks._strip_math(b)


def cls(s):
    t = s.strip()
    if re.fullmatch(r"\d+", t):
        return "digit"
    if t in {
        "+",
        "-",
        "*",
        "/",
        "=",
        "×",
        "÷",
        "\\times",
        "\\div",
        "\\cdot",
        "%",
        "$",
    } or re.fullmatch(r"[=+\-*/×÷]+", t):
        return "op"
    if t == "" or re.fullmatch(r"[\s.,:;!?()\[\]{}\\]+", s) or t in {"\\(", "\\)", "\\[", "\\]"}:
        return "punct"
    if re.fullmatch(r"[A-Za-z']+", t):
        return "word"
    return "misc"


def code_cls(s):
    t = s.strip()
    if t == "":
        return "ws"
    if re.fullmatch(r"\d+", t):
        return "digit"
    if t in KW:
        return "keyword"
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", t):
        return "ident"
    if re.fullmatch(r"[()\[\]{}]+", t):
        return "bracket"
    if re.fullmatch(r"[=+\-*/%<>!&|^~]+", t):
        return "op"
    if re.fullmatch(r"[.,:;]+", t):
        return "punct"
    return "misc"


def fwd(x):
    lg = m(x).logits
    if SHIFT:
        lg = torch.cat([lg[:, :1], lg[:, :-1]], 1)
    return lg


def gen_(prompt, length):
    return llada_generate(m, prompt, length, a.block, pol, MASK, STOP, shift=SHIFT)


def run_cons(it, pid):
    P = pid.shape[1]
    out, nfe, _ = gen_(pid, gen)
    y = out[0, P:]
    text0 = tok.decode(y, skip_special_tokens=True)
    ok0 = score(text0, it)
    ans0 = answer(text0)
    ids = y.tolist()
    strs = [tok.decode([t]) for t in ids]
    valid = [j for j, t in enumerate(ids) if t not in special]
    if a.task == "humaneval":
        pref, incode = "", {}
        for j in range(len(ids)):
            pref += strs[j]
            incode[j] = pref.count("```") % 2 == 1 and not strs[j].strip().startswith("```")
        valid = [j for j in valid if incode[j]]
        cf = code_cls
    else:
        cf = cls
    bycls = {}
    for j in valid:
        bycls.setdefault(cf(strs[j]), []).append(j)
    trials = []
    for c, js in sorted(bycls.items()):
        for j in rng.sample(js, min(a.per, len(js))):
            xx = out.clone()
            xx[0, P + j] = MASK
            lj = fwd(xx)[0, P + j].float()
            top2 = lj.topk(2).indices.tolist()
            alt = top2[0] if top2[0] != ids[j] else top2[1]
            prefix = torch.cat([pid, y[:j][None], torch.tensor([[alt]], device=pid.device)], 1)
            rem = gen - (j + 1)
            rem = max(a.block, math.ceil(rem / a.block) * a.block)
            o2, _, _ = gen_(prefix, rem)
            text1 = tok.decode(o2[0, P:], skip_special_tokens=True)
            ok1 = score(text1, it)
            changed = (ok1 != ok0) if a.task == "humaneval" else (answer(text1) != ans0)
            trials.append(
                dict(cls=c, j=j, tok=strs[j], alt=tok.decode([alt]), changed=bool(changed), ok1=ok1)
            )
    return dict(ok0=ok0, ans0=ans0, nfe=nfe, ntok=len(ids), trials=trials)


def run_calib(it, pid):
    P = pid.shape[1]
    x = torch.full((1, P + gen), MASK, dtype=torch.long, device="cuda")
    x[:, :P] = pid
    recs = []
    nfe = 0
    for b in range(gen // a.block):
        s0, s1 = P + b * a.block, P + (b + 1) * a.block
        while True:
            masked = x[0, s0:s1] == MASK
            if not masked.any():
                break
            logits = fwd(x)[0, s0:s1].float()
            nfe += 1
            probs = F.softmax(logits, -1)
            conf, x0 = probs.max(-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)
            prev = x[0, s0:s1].clone()
            sel = pol(conf, ent, masked, x0)
            eff = torch.where(masked, x0, prev)
            dupg = torch.zeros_like(masked)
            dupg[1:] |= eff[1:] == eff[:-1]
            dupg[:-1] |= eff[:-1] == eff[1:]
            if (x0[sel] == MASK).any():
                raise RuntimeError("Invalid mask prediction")
            cur = prev.clone()
            cur[sel] = x0[sel]
            pos = torch.nonzero(sel).flatten().tolist()
            if len(pos) >= 2:
                for c0 in range(0, len(pos), a.chunk):
                    ch = pos[c0 : c0 + a.chunk]
                    X = x.repeat(len(ch), 1)
                    X[:, s0:s1] = cur
                    for k, j in enumerate(ch):
                        X[k, s0 + j] = MASK
                    lg = fwd(X)
                    for k, j in enumerate(ch):
                        pj = lg[k, s0 + j].float()
                        t = int(x0[j])
                        recs.append(
                            [
                                round(float(conf[j]), 4),
                                int(int(pj.argmax()) != t),
                                int(bool(decode.NUM_MASK[t])),
                                int(bool(dupg[j])),
                                int(j > 0 and bool(sel[j - 1]) and int(x0[j - 1]) == t),
                                int(t in special),
                                len(pos),
                            ]
                        )
                    del lg, X
            x[0, s0:s1] = cur
        g = x[0, P:s1]
        hit = torch.isin(g, stop_t)
        if hit.any():
            x = x[:, : P + int(torch.nonzero(hit)[0]) + 1]
            break
    y = x[0, P:]
    text = tok.decode(y, skip_special_tokens=True)
    return dict(
        ok=score(text, it),
        nfe=nfe,
        ntok=int(y.numel()),
        cols=["conf", "flip", "digit", "dup_gate", "dup_left_cosel", "special", "k"],
        recs=recs,
    )


os.makedirs(os.path.dirname(outp), exist_ok=True)
f = open(outp, "a", encoding="utf-8")
t0 = time.time()
n = 0
for i in idx:
    if i in done:
        continue
    ram_guard()
    it = data[i]
    pid = prompt_ids(tok, it["q"], instr=(a.task.startswith("gsm8k")))
    torch.manual_seed(i)
    with torch.inference_mode():
        rec = run_cons(it, pid) if a.mode == "cons" else run_calib(it, pid)
    rec["i"] = i
    f.write(json.dumps(rec) + "\n")
    f.flush()
    n += 1
    if n % 10 == 0:
        print(f"[{n}] {(time.time() - t0) / n:.1f}s/q", flush=True)
print("DONE", pre, a.task, a.model, n, flush=True)
