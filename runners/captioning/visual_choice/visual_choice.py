"""Grounded SDAR validation on LEVIR-CC."""

import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from runners.captioning.grounding.data import OBJECTS, load_rows, sample
from runners.captioning.grounding.evaluate import STABLE, normalize
from runners.captioning.grounding.sdar import BLOCK, EOS, MASK, GroundedSDAR
from runners.captioning.grounding.train import MODEL, ROOT, offsets, restore, save_json
from third_party.sdar.generate import block_diffusion_generate
from utils.paths import stage

OUT = stage("visual_choice")
ACTIONS = {
    "added": r"\b(new|built|constructed|added|appears?|appeared|erected)\b",
    "removed": r"\b(removed|demolished|disappears?|disappeared|razed)\b",
}
VIEWS = ("AB", "AA", "BB")
THRESHOLDS = (0.7, 0.6, 0.8)


def hits(text, lexicon):
    return {k for k, pattern in lexicon.items() if re.search(pattern, text.lower())}


def labels(row, mask):
    out = {"presence": "change" if row["changed"] else "stable"}
    if not row["changed"]:
        return out

    classes = set(mask.unique().tolist()) - {0}
    obj = {(1,): "road", (2,): "building"}.get(tuple(sorted(classes)))
    refs = row["captions"]
    if not obj or sum(hits(t, OBJECTS) == {obj} for t in refs) < 3:
        return out
    if any(hits(t, OBJECTS) - {obj} for t in refs):
        return out
    out["object"] = obj
    actions = [hits(t, ACTIONS) for t in refs]
    for action in ACTIONS:
        support = sum(
            a == {action}
            and hits(t, OBJECTS) == {obj}
            and not re.search(r"\b(no|not|never|without)\b", t.lower())
            for a, t in zip(actions, refs)
        )
        if support >= 3 and all(not (a - {action}) for a in actions):
            out["direction"] = action
    return out


def alternatives(targets):
    yield "presence", {
        "change": ("some changes are visible.", "some"),
        "stable": ("no changes are visible.", "no"),
    }
    if "object" in targets:
        yield "object", {k: (f"a {k} has changed.", k) for k in ("building", "road")}
    if "direction" in targets:
        obj = targets["object"]
        yield "direction", {k: (f"a {obj} was {k}.", k) for k in ACTIONS}


def score(net, views, sentence, fact):
    tokens, spans = offsets(net.tok, sentence)
    start = sentence.index(fact)
    idx = [i for i, (a, b) in enumerate(spans) if a < start + len(fact) and b > start]
    assert idx
    seq = net.prefix.tolist() + tokens + [EOS[0]]
    seq += [MASK] * (-len(seq) % BLOCK)
    ids = torch.tensor(seq, device=net.device).repeat(3, 1)
    positions = [len(net.prefix) + i for i in idx]
    masked = torch.zeros_like(ids, dtype=torch.bool)
    masked[:, positions] = True
    target = ids[masked].reshape(3, -1)
    ids[masked] = MASK
    logits = net.denoise(ids, views, masked)
    logp = logits.log_softmax(-1).gather(1, target.reshape(-1, 1)).view_as(target)
    return logp.mean(1).tolist()


def candidate_matches(text, targets, task):
    s = normalize(text)
    if task == "presence" and targets[task] == "stable":
        return s in STABLE
    if s in STABLE or re.search(r"\b(no|not|never|without|unchanged|identical)\b", s):
        return False
    if task == "presence":
        return bool(
            hits(s, ACTIONS) or re.search(r"\b(changed|widened|expanded|extended|replaced)\b", s)
        )
    if hits(s, OBJECTS) != {targets["object"]}:
        return False
    return task == "object" or hits(s, ACTIONS) == {targets["direction"]}


def win(m):
    return (m > 0) + 0.5 * (m == 0)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for task, margin in r["margins"].items():
            item = (list(map(float, margin)), r["candidate_hits"][task])
            for group in (task, task + "/" + r["targets"][task]):
                groups[group].append(item)
            if not item[1][0]:
                groups[task + "/native_lexical_miss"].append(item)
    summary = {}
    rng = np.random.default_rng(42)
    for group, items in groups.items():
        m = np.array([x[0] for x in items])
        rates = np.array([[win(v) for v in row] for row in m])
        diff = rates[:, 0] - rates[:, 1:].mean(1)
        bootstrap = [float(rng.choice(diff, len(diff)).mean()) for _ in range(2000)]
        summary[group] = dict(
            n=len(m),
            win_rates=dict(zip(VIEWS, rates.mean(0).tolist())),
            ties=dict(zip(VIEWS, (m == 0).sum(0).tolist())),
            mean_margins=dict(zip(VIEWS, m.mean(0).tolist())),
            AB_minus_mean_control_win=float(diff.mean()),
            paired_95ci=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            native_lexical_hits=sum(x[1][0] for x in items),
            any_candidate_lexical_hits=sum(any(x[1]) for x in items),
        )
    return summary


def caption_with_threshold(net, pair, threshold):
    def decode(*args, **kwargs):
        kwargs["confidence_threshold"] = threshold
        return block_diffusion_generate(*args, **kwargs)

    torch.manual_seed(42)
    return net.caption(pair, decode)


@torch.inference_mode()
def main():
    rows = sorted(
        load_rows(ROOT / "data")["val"], key=lambda r: hashlib.sha256(r["name"].encode()).digest()
    )
    assert len(rows) == 1333
    path = ROOT / "grounded/best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["settings"]["arm"] == "grounded"
    net = GroundedSDAR(MODEL, "grounded")
    restore(net, ck["weights"])
    net.eval()
    protocol = dict(
        split="val",
        n=len(rows),
        checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        views=VIEWS,
        thresholds=THRESHOLDS,
        score="mean masked fact-token log probability, correct minus alternative; ties half credit",
        control="AB accuracy minus mean of AA and BB accuracy for the original AB label",
        coverage="lexical proxies from three deterministic native decodes, not human-judged correctness",
    )
    if (OUT / "protocol.json").exists():
        assert json.loads((OUT / "protocol.json").read_text()) == json.loads(json.dumps(protocol))
    save_json(OUT / "protocol.json", protocol)
    folder = OUT / "rows"
    folder.mkdir(exist_ok=True)
    results = []
    started = time.monotonic()
    fresh = 0
    for row in rows:
        dest = folder / (row["name"] + ".json")
        if dest.exists():
            record = json.loads(dest.read_text())
        else:
            pair, mask = sample(row)
            targets = labels(row, mask)
            captions = [caption_with_threshold(net, pair, t) for t in THRESHOLDS]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                views, _ = net.visual_prefix(torch.stack([pair, pair[[0, 0]], pair[[1, 1]]]))
                scores, margins = {}, {}
                for task, choices in alternatives(targets):
                    scores[task] = {k: score(net, views, *v) for k, v in choices.items()}
                    correct = targets[task]
                    other = next(k for k in choices if k != correct)
                    margins[task] = (np.array(scores[task][correct]) - scores[task][other]).tolist()
            record = dict(
                name=row["name"],
                refs=row["captions"],
                targets=targets,
                captions=captions,
                scores=scores,
                margins=margins,
                candidate_hits={
                    t: [candidate_matches(c, targets, t) for c in captions] for t in targets
                },
            )
            save_json(dest, record)
            fresh += 1
        results.append(record)
        save_json(
            OUT / "progress.json",
            dict(
                done=len(results),
                total=len(rows),
                seconds_per_image=(time.monotonic() - started) / max(1, fresh),
            ),
        )
    save_json(OUT / "comparison.json", summarize(results))


if __name__ == "__main__":
    main()

__all__ = [
    "load_rows",
    "sample",
    "GroundedSDAR",
    "MASK",
    "BLOCK",
    "EOS",
    "block_diffusion_generate",
    "MODEL",
    "ROOT",
    "score",
]
