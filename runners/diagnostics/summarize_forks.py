"""Summarise completed, question-level paired interventions; standard library only."""

import json
import random
import statistics
import sys
from pathlib import Path


def interval(values):
    if not values:
        return None
    rng = random.Random(731)
    means = sorted(100 * sum(rng.choices(values, k=len(values))) / len(values) for _ in range(4000))
    return [round(means[99], 3), round(means[3899], 3)]


def analyse(rows):
    eligible = [r for r in rows if r["trials"]]
    summary = dict(
        n=len(rows),
        eligible=len(eligible),
        primary_multi=sum(len(r["trials"][0]["group"]["fragile"]) >= 2 for r in eligible),
        replay_verified=sum(r["replay_verified"] for r in rows),
    )
    if not rows:
        return summary
    for r in eligible:
        for t in r["trials"]:
            assert t["base_suffix_nfe"] == t["low"]["suffix_nfe"] == t["fragile"]["suffix_nfe"]
            assert len(t["group"]["low"]) == len(t["group"]["fragile"])
    primary_diffs = []
    for row in rows:
        trial = next(iter(row["trials"]), None)
        base = int(row["base"]["ok"])
        primary_diffs.append(
            {k: int(trial[k]["ok"]) - base if trial else 0 for k in ("low", "fragile")}
        )
    for k in ("low", "fragile"):
        diff = [d[k] for d in primary_diffs]
        summary[k] = dict(
            fixed=diff.count(1),
            broken=diff.count(-1),
            net_pp=round(100 * statistics.mean(diff), 3),
            ci95_pp=interval(diff),
        )
    paired = [d["fragile"] - d["low"] for d in primary_diffs]
    summary["fragile_minus_low"] = dict(
        net_pp=round(100 * statistics.mean(paired), 3), ci95_pp=interval(paired)
    )

    for name, arms in (
        ("fragile_only", ("fragile",)),
        ("low_only", ("low",)),
        ("either", ("fragile", "low")),
    ):
        fixes = [
            int(not r["base"]["ok"] and any(t[k]["ok"] for t in r["trials"] for k in arms))
            for r in rows
        ]
        summary["sampled_oracle_" + name] = dict(
            fixed=sum(fixes),
            gain_pp=round(100 * statistics.mean(fixes), 3),
            ci95_pp=interval(fixes),
        )
    summary["base_correct"] = sum(r["base"]["ok"] for r in rows)
    summary["same_primary_sets"] = sum(
        r["trials"][0]["group"]["low"] == r["trials"][0]["group"]["fragile"] for r in eligible
    )
    summary["median_seconds_per_question"] = statistics.median(r["seconds"] for r in rows)
    summary["primary_by_group"] = {}
    for r in eligible:
        trial = r["trials"][0]
        group = trial["group"]
        digit, duplicate = any(group["digit"]), any(group["duplicate"])
        kind = "digit_and_duplicate" if digit and duplicate else "digit" if digit else "duplicate"
        size = "multi" if len(group["fragile"]) > 1 else "single"
        for key in (kind, size):
            counts = summary["primary_by_group"].setdefault(
                key, dict(n=0, base_wrong=0, fixed=0, broken=0)
            )
            counts["n"] += 1
            counts["base_wrong"] += not r["base"]["ok"]
            counts["fixed"] += not r["base"]["ok"] and trial["fragile"]["ok"]
            counts["broken"] += r["base"]["ok"] and not trial["fragile"]["ok"]
    summary["elapsed_question_seconds"] = round(sum(r["seconds"] for r in rows), 2)
    return summary


if __name__ == "__main__":
    rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("q*.json"))]
    print(json.dumps(analyse(rows), indent=2))
