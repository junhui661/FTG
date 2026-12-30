"""FTG benchmark entry point."""

import argparse
import json
import os
from pathlib import Path

from utils.paths import CHECKPOINTS, ROOT


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate parallel diffusion decoding")
    p.add_argument("--config", type=Path, default=ROOT / "configs/llada.json")
    p.add_argument(
        "--task", choices=["gsm8k", "math500", "humaneval", "mbpp", "svamp", "tabmwp", "chartqa"]
    )
    p.add_argument(
        "--method",
        choices=[
            "native",
            "s2d2",
            "eb_tacg",
            "ftg",
            "fixed",
            "threshold",
            "eb",
            "tacg_default",
            "digit",
            "repetition",
            "random",
            "low",
            "adas",
            "pact",
            "tacg",
            "uncode",
        ],
    )
    p.add_argument("--pact-tau", type=float, default=None)
    p.add_argument("--gamma", type=float)
    p.add_argument("--tau", type=float)
    p.add_argument("--mode", choices=["text", "image"])
    p.add_argument("--limit", type=int)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    p.add_argument("--output", type=Path)
    p.add_argument("--split", choices=["test", "train", "dev", "heldout", "val", "combined"])
    p.add_argument("--trace", action="store_true")
    p.add_argument(
        "--dry-run", action="store_true", help="Resolve the run without loading data or weights"
    )
    a = p.parse_args()
    c = json.loads(a.config.read_text(encoding="utf8"))
    for k in ["task", "method", "gamma", "tau", "mode"]:
        if getattr(a, k) is not None:
            c[k] = getattr(a, k)
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    if a.pact_tau is not None and c["method"] != "pact":
        p.error("--pact-tau requires --method pact")
    if c["method"] == "pact":
        c["pact_tau"] = a.pact_tau if a.pact_tau is not None else 0.3
        if not 0 <= c["pact_tau"] <= 1:
            p.error("Invalid PACT threshold")
    if not a.split:
        a.split = "combined" if c["task"] == "svamp" else c.get("split", "test")
    c.update(
        split=a.split,
        limit=a.limit,
        trace=a.trace,
        data_root=str(a.data_root.resolve()),
        checkpoint=str((a.checkpoint or CHECKPOINTS / c["checkpoint"]).resolve()),
    )
    if c["task"] in ("tabmwp", "chartqa"):
        if (
            c["model"] != "sdar"
            or c["method"] not in ("native", "tacg", "s2d2")
            or a.gamma is not None
            or a.trace
        ):
            p.error("Use an SDAR config with native, s2d2 or tacg")
        if not 0 <= c["tau"] <= 1:
            p.error("Invalid tau")
        if c["task"] == "tabmwp" and a.split not in ("dev", "test"):
            p.error("TabMWP uses the dev or test split")
        if c["task"] == "chartqa" and (a.split != "val" or c["mode"] != "image"):
            p.error("ChartQA uses --mode image --split val")
        name = f"{c['task']}_{c['mode']}_{c['method']}_t{c['tau']:g}_{a.split}"
    else:
        if (
            c["model"] not in ("llada8b", "llada15", "dream7b")
            or a.mode
            or c["method"] in ("native", "s2d2")
        ):
            p.error("Use a language policy and a LLaDA or Dream config")
        if c["task"] not in c["lengths"]:
            p.error("Task not supported by this config")
        valid = {"gsm8k": ("train", "heldout", "test"), "svamp": ("combined",)}
        if a.split not in valid.get(c["task"], ("test",)):
            p.error("Invalid split for this task")
        if c["gamma"] < 0 or not 0 <= c["tau"] <= 1:
            p.error("Invalid gamma or tau")
        c["length"] = c.pop("lengths")[c["task"]]
        name = f"{c['task']}_{c['model']}_{c['method']}_g{c['gamma']:g}_t{c['tau']:g}_{a.split}"
    if c["method"] == "pact":
        name += f"_p{c['pact_tau']:g}"
    if a.limit:
        name += f"_{a.limit}"
    out = (a.output or ROOT / "outputs" / name).resolve()
    c["output"] = str(out)
    return a, c, out


def main():
    a, c, out = parse_args()
    print(json.dumps(c, indent=2))
    if a.dry_run:
        return
    if not Path(c["checkpoint"]).is_dir():
        raise SystemExit("Missing checkpoint. Supply --checkpoint with a local model directory.")
    os.environ["FTG_DATA"] = c["data_root"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "predictions.jsonl").exists():
        raise SystemExit("Output already contains predictions. Choose another --output.")
    with (out / "config.json").open("x", encoding="utf8") as f:
        json.dump(c, f, indent=2)
    if c["task"] in ("tabmwp", "chartqa"):
        from runners.tables import run

        run(c, out)
    else:
        from runners.language import run

        run(c, out)


if __name__ == "__main__":
    main()
