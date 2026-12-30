"""Add the standard English METEOR 1.5 corpus score to the paired caption report."""

import argparse
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()))


def main(archive, jar):
    result = {}
    jar = jar.resolve()
    proc = subprocess.Popen(
        ["java", "-Xmx1600M", "-jar", jar.name, "-", "-", "-stdio", "-l", "en", "-norm"],
        cwd=jar.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        text=True,
        bufsize=1,
    )

    def send(command):
        proc.stdin.write(command + "\n")
        proc.stdin.flush()

    @lru_cache(maxsize=45000)
    def stat(refs, hyp):
        send(" ||| ".join(("SCORE", *refs, hyp)))
        ans = proc.stdout.readline().strip()
        if not ans:
            raise RuntimeError("METEOR produced no alignment statistics")
        return ans

    try:
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("invalid results archive")
            for split in ("val", "test"):
                refs = json.loads(z.read(split + "_refs.json"))
                caps = json.loads(z.read(split + "_captions.json"))
                report = json.loads(z.read(split + "_metrics.json"))
                assert len(refs) == report["n"]
                by_output = {}
                for arm, scores in report["arms"].items():
                    assert caps[arm].keys() == refs.keys()
                    lines = tuple(normalize(caps[arm][n]) for n in refs)
                    if lines not in by_output:
                        stats = [stat(tuple(r), t) for r, t in zip(refs.values(), lines)]
                        send("EVAL ||| " + " ||| ".join(stats))
                        for _ in stats:
                            float(proc.stdout.readline().strip())
                        by_output[lines] = 100 * float(proc.stdout.readline().strip())
                    scores["METEOR"] = by_output[lines]
                result[split] = report
    finally:
        proc.terminate()
        proc.wait()
    dest = archive.with_name("paper_metrics.json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for split, r in result.items():
        for a, v in r["arms"].items():
            print(
                split, a, *[round(v[k], 3) for k in ("BLEU4", "METEOR", "ROUGE_L", "CIDEr", "OA")]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("meteor_jar", type=Path)
    args = parser.parse_args()
    main(args.archive, args.meteor_jar)
