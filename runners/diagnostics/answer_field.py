import json
import math
import os

from utils.language import HF, ROOT

DIRS = {"llada8b": "LLaDA-8B-Instruct", "dream7b": "Dream-v0-Instruct-7B"}
from transformers import AutoTokenizer


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def boxed_span(text):
    """char span of the content of the last \\boxed{...} (balanced braces), or None."""
    s = text.rfind("\\boxed{")
    if s < 0:
        return None
    i, depth = s + len("\\boxed{"), 1
    for k in range(i, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return (s, k + 1)
    return None


OUT = {}
for m, d in DIRS.items():
    tok = AutoTokenizer.from_pretrained(os.path.join(HF, d), trust_remote_code=True)
    prof = [
        json.loads(l)
        for l in open(os.path.join(ROOT, "results", f"consistency_gsm8ktrain_{m}_g1.jsonl"))
    ]
    dec = {}
    for l in open(os.path.join(ROOT, f"gsm8k_{m}_eb_g1_t0.8_train", "predictions.jsonl")):
        r = json.loads(l)
        dec[r["i"]] = r
    stats, chk = {}, dict(records=0, nfe_mismatch=0, trials=0, tok_mismatch=0, no_box=0)
    for p in prof:
        r = dec.get(p["i"])
        if r is None:
            continue
        chk["records"] += 1
        if r["nfe"] != p["nfe"] or r["ntok"] != p["ntok"]:
            chk["nfe_mismatch"] += 1
            continue
        try:
            enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
        except (KeyError, NotImplementedError):
            ids = tok(r["text"], add_special_tokens=False)["input_ids"]
            ends = [len(tok.decode(ids[: k + 1])) for k in range(len(ids))]
            offs = [(0 if k == 0 else ends[k - 1], ends[k]) for k in range(len(ids))]
        span = boxed_span(r["text"])
        if span is None:
            chk["no_box"] += 1
        for t in p["trials"]:
            chk["trials"] += 1
            j = t["j"]
            if j >= len(ids) or tok.decode([ids[j]]) != t["tok"]:
                chk["tok_mismatch"] += 1
                continue
            a, b = offs[j]
            loc = "answer" if span and a < span[1] and b > span[0] else "reasoning"
            if not p["ok0"]:
                continue
            s = stats.setdefault(t["cls"], {}).setdefault(loc, [0, 0])
            s[0] += int(not t["ok1"])
            s[1] += 1
    res = {}
    for c, v in stats.items():
        res[c] = {}
        for loc in ("answer", "reasoning", "all"):
            k, n = (
                (
                    v.get("answer", [0, 0])[0] + v.get("reasoning", [0, 0])[0],
                    v.get("answer", [0, 0])[1] + v.get("reasoning", [0, 0])[1],
                )
                if loc == "all"
                else tuple(v.get(loc, [0, 0]))
            )
            res[c][loc] = dict(
                breaks=k, n=n, rate=round(100 * k / n, 2) if n else None, ci=wilson(k, n)
            )
    OUT[m] = dict(check=chk, classes=res)
    print(m, json.dumps(chk))
    for c, v in sorted(res.items()):
        print("  ", c, {loc: (x["breaks"], x["n"], x["rate"]) for loc, x in v.items()})
json.dump(OUT, open(os.path.join(ROOT, "answer_field.json"), "w"), indent=1)
print("written", os.path.join(ROOT, "answer_field.json"))
