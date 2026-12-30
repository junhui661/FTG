"""Prepare the pinned official TabMWP data and a reproducible numeric screen."""

import hashlib
import json
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(os.environ.get("FTG_DATA", Path(__file__).resolve().parents[1] / "datasets")) / "tabmwp"
REV = "5a1a52214521590b075f545b76a4f5ce666345e3"
SHAS = {
    "dev": "5506b356bc3e45b0aa8d245dc3f927a67da3f50f",
    "test": "eb3a92279b57aa84ce7bb7d3051c7b9749a1aadc",
}
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
OP = r"(?:\+|[-−×÷*/])"
ARITH = re.compile(r"[$£]?\d[\d,.]*\s*(?:%\s*)?" + OP + r"\s*[$£]?\d")


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)


def numeric(value):
    s = str(value).strip().replace("−", "-").strip("$£").strip()
    if re.fullmatch(NUMBER + r"%?", s):
        return Fraction(s.rstrip("%").replace(",", ""))
    if re.fullmatch(r"[+-]?\d+\s*/\s*[1-9]\d*", s):
        return Fraction(s.replace(" ", ""))
    return None


def family(row):
    if (
        row["ques_type"] != "free_text"
        or row["ans_type"] not in {"integer_number", "decimal_number"}
        or numeric(row["answer"]) is None
    ):
        return None
    sol = row["solution"].lower()
    question = row["question"].lower()
    if (
        re.search(r"\b(mean|average)\b", question)
        and re.search(r"\b(add|sum|total)\b", sol)
        and re.search(r"divid|÷", sol)
    ):
        return "mean"
    if (
        "range" in question
        and re.search("greatest|largest|maximum", sol)
        and re.search("least|smallest|minimum", sol)
        and re.search("subtract|minus|−", sol)
    ):
        return "range"
    expressions = set()
    for line in sol.splitlines():
        if "=" not in line:
            continue

        for side in line.split("="):
            tokens = re.findall(r"(?<=\d)\s*%?\s*(" + OP + r")\s*[$£]?\s*(?=\d)", side)
            if ARITH.search(side) and tokens:
                expressions.add((re.sub(r"\s", "", side.strip()), tuple(tokens)))
    n = sum(len(ops) for _, ops in expressions)
    if n >= 2:
        return (
            "repeated_sum"
            if all(op == "+" for _, ops in expressions for op in ops)
            else "other_multistep_arithmetic"
        )
    return None


def load_split(split):
    path = ROOT / f"problems_{split}.json"
    if path.exists():
        raw = path.read_bytes()
    else:
        import requests

        url = f"https://raw.githubusercontent.com/lupantech/PromptPG/{REV}/data/tabmwp/{path.name}"
        response = requests.get(url, timeout=(10, 90))
        response.raise_for_status()
        raw = response.content
    digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if digest != SHAS[split]:
        raise ValueError(f"Unexpected TabMWP file content for {path.name} at revision {REV}")
    rows = json.loads(raw)
    if not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return rows


# Preserve the published split order.
SPLIT_SALT = "tabmwp-ftg-v1"


def selection(rows, split):
    groups = {i: g for i, row in rows.items() if (g := family(row))}
    ordered = sorted(
        groups, key=lambda i: hashlib.sha256(f"{SPLIT_SALT}|{split}|{i}".encode()).digest()
    )
    selected = ordered[:120] if split == "dev" else ordered
    save(
        ROOT / f"{split}_manifest.json",
        {
            "eligible": len(groups),
            "ids": selected,
            "all_families": dict(Counter(groups.values())),
            "selected_families": dict(Counter(groups[i] for i in selected)),
        },
    )
    return selected
