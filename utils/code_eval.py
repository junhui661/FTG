"""Run each generated program and its tests in a disposable Linux container."""

import os
import subprocess
import uuid

IMAGE = os.environ.get("FTG_EVAL_IMAGE", "ftg-eval")


def run_program(prog, timeout=15):
    name = "ftg-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--pids-limit=32",
        "--memory=1536m",
        "--cpus=1",
        "--env",
        "OPENBLAS_NUM_THREADS=1",
        IMAGE,
        "python",
        "-I",
        "-B",
        "-",
    ]
    try:
        result = subprocess.run(
            cmd,
            input=prog.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return False
    if result.returncode in (125, 126, 127):
        raise RuntimeError("Container failed to start. Check Docker and the evaluation image.")
    return result.returncode == 0


def check_environment():
    if not run_program("import numpy\nassert 1") or run_program("assert False"):
        raise RuntimeError("The code evaluation image failed its self-test.")
