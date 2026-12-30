"""Inspect or launch a benchmark suite in separate Python processes."""

import argparse
import json
import shlex
import subprocess
import sys

from utils.paths import ROOT

SUITES = json.loads((ROOT / "configs/experiments.json").read_text())


def arguments(suite, job):
    config, task, method, *values = job
    args = ["--config", f"configs/{config}.json", "--task", task, "--method", method]
    if values:
        args.extend(["--pact-tau" if method == "pact" else "--gamma", str(values[0])])
    if task == "gsm8k" and suite in {"supplement", "llada15"}:
        args.extend(["--split", "heldout"])
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--task")
    parser.add_argument("--model", choices=["llada", "llada15", "dream"])
    parser.add_argument("--run", action="store_true", help="Execute the listed commands")
    a = parser.parse_args()
    jobs = [
        j
        for j in SUITES[a.suite]
        if (not a.task or j[1] == a.task) and (not a.model or j[0] == a.model)
    ]
    if not jobs:
        parser.error("No matching experiments")
    for job in jobs:
        cmd = ["main.py", *arguments(a.suite, job)]
        print(shlex.join(["python", *cmd]), flush=True)
        if a.run:
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
