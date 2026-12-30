"""Score every caption system against identical references and subsets."""

import argparse
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path


def normalize(s):
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower()))


def read(p):
    return Path(p).read_text(encoding="utf8")


def predictions(path, field=None):
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in read(path).splitlines() if line.strip()]
        rows = [r for r in rows if r.get("bench", "LEVIR") == "LEVIR"]
        if len({r["name"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image IDs")
        return {r["name"]: r[field or "text"] for r in rows}
    if path.is_dir():
        rows = [json.loads(read(p)) for p in sorted(path.glob("*.json"))]
        if len({row["name"] for row in rows}) != len(rows):
            raise ValueError("Duplicate image IDs")
        return {row["name"]: row[field or "text"] for row in rows}
    data = json.loads(read(path))
    if field:
        return data[field]
    if isinstance(data.get("C"), dict):
        return data["C"]
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--references", type=Path, required=True, help="LevirCCcaptions.json")
    p.add_argument("--system", nargs=2, action="append", metavar=("NAME", "PATH"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor import meteor
    from pycocoevalcap.rouge.rouge import Rouge

    rows = [r for r in json.loads(read(a.references))["images"] if r["split"] == "test"]
    refs = {r["filename"]: [normalize(s["raw"]) for s in r["sentences"]] for r in rows}
    changed = {r["filename"] for r in rows if r["changeflag"] == 1}
    if len(refs) != len(rows) or len(rows) != 1929 or len(changed) != 964:
        raise ValueError("Unexpected LEVIR-CC test split")
    systems = {}
    for name, path in a.system:
        file, _, field = path.partition("#")
        systems[name] = predictions(Path(file), field or None)
    if len(systems) != len(a.system):
        raise ValueError("Duplicate system names")
    for name, caps in systems.items():
        if caps.keys() != refs.keys():
            raise ValueError(f"{name} does not cover the exact test set")
    jar = Path(meteor.__file__).with_name("meteor-1.5.jar")
    report = {}
    with subprocess.Popen(
        ["java", "-Xmx1400M", "-jar", jar.name, "-", "-", "-stdio", "-l", "en", "-norm"],
        cwd=jar.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def send(s):
            print(s, file=proc.stdin, flush=True)

        @lru_cache(maxsize=24000)
        def stats(ref, hyp):
            send(" ||| ".join(["SCORE", *ref, hyp]))
            result = proc.stdout.readline().strip()
            if not result:
                raise ValueError("METEOR returned empty statistics")
            return result

        try:
            for group, ids in (
                ("all", sorted(refs)),
                ("change", sorted(changed)),
                ("no_change", sorted(set(refs) - changed)),
            ):
                r = {k: refs[k] for k in ids}
                scores = {}
                for tag, caps in systems.items():
                    h = {k: [normalize(caps[k])] for k in ids}
                    b, _ = Bleu(4).compute_score(r, h)
                    ro, _ = Rouge().compute_score(r, h)
                    ci, _ = Cider().compute_score(r, h)
                    send("EVAL ||| " + " ||| ".join(stats(tuple(r[k]), h[k][0]) for k in ids))
                    for _ in ids:
                        float(proc.stdout.readline())
                    scores[tag] = dict(
                        BLEU4=100 * b[-1],
                        ROUGE_L=100 * ro,
                        CIDEr=100 * ci,
                        METEOR=100 * float(proc.stdout.readline()),
                    )
                report[group] = dict(n=len(ids), scores=scores)
        finally:
            proc.terminate()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
