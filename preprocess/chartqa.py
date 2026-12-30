"""Numeric validation subset of ChartQA."""

import hashlib
import io
import re

CALC = re.compile(
    r"\b(sum|total|average|mean|median|difference|ratio|how many more|how much more|how many fewer|how much less|subtract|deduct|combined|minus|add|divided|product|multiply|times|percentage increase|percentage decrease)\b",
    re.I,
)


def number(s):
    s = str(s).strip().lower().replace("−", "-")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+|\d{1,3}(?:,\d{3})+(?:\.\d*)?)%?", s):
        return None
    return float(s.rstrip("%").replace(",", "")) / (100 if s.endswith("%") else 1)


def matches(pred, labels, relaxed):
    for ref in labels:
        if str(ref).strip().lower() == pred.strip().lower():
            return True
        p, g = number(pred), number(ref)
        if (
            p is not None
            and g is not None
            and abs(p - g) <= max(1e-10, (0.05 if relaxed else 0) * abs(g))
        ):
            return True
    return False


def sample_val(meta):
    groups = [[], []]
    for i, r in enumerate(meta):
        if all(number(l) is not None for l in r["label"]):
            key = hashlib.sha256(("chartqa-gate-v1|" + str(i) + "|" + r["query"]).encode()).digest()
            groups[int(bool(CALC.search(r["query"])))].append((key, i))
    ordered = [sorted(g) for g in groups]
    picked = ordered[0][:100] + ordered[1][:100]
    picked += sorted(ordered[0][100:] + ordered[1][100:])[: 200 - len(picked)]
    assert len(picked) == 200
    return [i for _, i in sorted(picked)]


def load(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    meta = table.select(["query", "label"]).to_pylist()
    ids = sample_val(meta)
    return {i: dict(meta[i], image=table["image"][i].as_py()["bytes"]) for i in ids}


def inputs_for(proc, device, row):
    import torch
    from PIL import Image

    with Image.open(io.BytesIO(row["image"])) as img:
        message = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": row["query"] + "\nAnswer with a single word or a short phrase.",
                    },
                ],
            }
        ]
        prompt = proc.apply_chat_template(message, add_generation_prompt=True)
        return proc(images=img.convert("RGB"), text=prompt, return_tensors="pt").to(
            device, torch.bfloat16
        )
