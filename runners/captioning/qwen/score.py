import json
import re

from runners.captioning.grounding.evaluate import DIRECTION, normalize, summary
from runners.captioning.grounding.train import save_json
from utils.paths import stage

root = stage("qwen")
report = {}
for arm in ("baseline", "adapter_only", "grounded"):
    out = root / arm
    dest = out / json.loads((out / "predicted.json").read_text())["folder"]
    rows = [json.loads(p.read_text()) for p in sorted(dest.glob("*.json"))]
    assert len(rows) == 1929
    metrics = summary(rows)
    eligible = missed = 0
    for r in rows:
        if not r["changed"]:
            continue
        voted = [
            k
            for k, rx in DIRECTION.items()
            if sum(bool(re.search(rx, normalize(t))) for t in r["refs"]) >= 3
        ]
        if len(voted) != 1:
            continue
        rx = DIRECTION[voted[0]] + (r"|\bappears?\b" if voted[0] == "appearance" else "")
        eligible += 1
        missed += int(not re.search(rx, normalize(r["text"])))
    assert eligible == 608
    metrics["direction_inflection_check"] = dict(eligible=eligible, missed=missed)
    save_json(out / "metrics.json", metrics)
    report[arm] = metrics
save_json(root / "three_arm_comparison.json", report)
