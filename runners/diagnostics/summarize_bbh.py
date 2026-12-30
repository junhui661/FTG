import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2] / "outputs" / "bbh"
report = {}
for model in ("llada8b", "dream7b"):
    arms = {}
    for folder in (root / "rows" / model).iterdir():
        rows = [json.loads((folder / f"{i:03}.json").read_text()) for i in range(250)]
        assert [r["i"] for r in rows] == list(range(250))
        arms[folder.name] = np.array([[100 * r["ok"], r["nfe"], r["sec"]] for r in rows])
    assert len(arms) == 12
    raw = {k: v.mean(0).tolist() for k, v in arms.items()}
    rng = np.random.default_rng(1987)
    idx = rng.integers(0, 250, (4000, 250))
    bm = {k: v[idx, :2].mean(1) for k, v in arms.items()}
    paired = {}
    for g in (3, 10):
        key = f"ftg_{g}"
        for base in ("eb", "pact"):
            keys = [k for k in arms if k.startswith(base + "_")]

            def delta(point, others):
                pts = sorted((x[1], x[0]) for x in others)
                nfe, acc = np.array(pts).T
                if point[1] < nfe[0] or point[1] > nfe[-1]:
                    return np.nan
                return float(point[0] - np.interp(point[1], nfe, acc))

            draws = np.array([delta(bm[key][j], [bm[k][j] for k in keys]) for j in range(len(idx))])
            est = delta(raw[key], [raw[k] for k in keys])
            good = draws[np.isfinite(draws)]
            paired[f"{key}-{base}"] = dict(
                delta_pp=est if np.isfinite(est) else None,
                coverage=len(good) / len(idx),
                CI95=(
                    np.percentile(good, [2.5, 97.5]).tolist()
                    if np.isfinite(est) and len(good) >= 3800
                    else None
                ),
            )
    report[model] = dict(columns=["accuracy_pct", "mean_nfe", "mean_sec"], arms=raw, paired=paired)
(root / "summary.json").write_text(json.dumps(report, indent=2))
