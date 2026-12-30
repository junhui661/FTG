"""Constrained FTG for which subject changed in a compound road/building caption."""

import hashlib
import json
import re

import numpy as np
import torch
from runners.captioning.facts.features import OUT, base, checkpoint, read, save
from runners.captioning.facts.verifier import OBJS, Verifier, load_x

DIR = OUT / "subject_gate"
SCHEMES = ("A", "vision", "parallel", "subject_first", "predicate_first")
PAT = re.compile(
    r"^(.+?) and (.+?) (appear(?:s|ed)?|are built|were built|have appeared|have been built)(\b.*)$",
    re.I,
)


def variants(text):
    m = PAT.fullmatch(text.strip())
    if not m:
        return None
    s1, s2, verb, tail = m.groups()
    if len(s1.split()) > 5 or len(s2.split()) > 5:
        return None
    a = base.v.hits(s1, base.v.OBJECTS)
    b = base.v.hits(s2, base.v.OBJECTS)
    if len(a) != 1 or len(b) != 1 or a == b:
        return None
    result = {"both": text}
    for noun, label in ((s1, next(iter(a))), (s2, next(iter(b)))):
        singular = bool(re.match(r"^(a|an|one|another)\b", noun, re.I))
        vf = verb.lower()
        if vf in ("appears", "appear"):
            vf = "appears" if singular else "appear"
        elif singular:
            vf = {
                "are built": "is built",
                "were built": "was built",
                "have appeared": "has appeared",
                "have been built": "has been built",
            }.get(vf, vf)
        result[label] = noun + " " + vf + tail
    return result


@torch.no_grad()
def probabilities(split):
    names, x = load_x(split)
    logits = []
    for tag in ("spatial_41", "spatial_73"):
        model = Verifier(True).cuda().eval()
        model.load_state_dict(torch.load(OUT / (tag + ".pt"), weights_only=True))
        logits.append(torch.cat([model(part)[0][:, 1:3].cpu() for part in x.split(128)]))
    return dict(zip(names, ((logits[0] + logits[1]) / 2).sigmoid().tolist()))


def branch_scores(net, visual, subject):

    text = subject + " appeared."
    toks, spans = base.v.offsets(net.tok, text)
    pred = [
        len(net.prefix) + i
        for i, (a, b) in enumerate(spans)
        if b > len(subject) + 1 and a < len(text) - 1
    ]
    sub = [len(net.prefix) + i for i, (a, b) in enumerate(spans) if a < len(subject) and b > 0]
    assert pred and sub and not set(pred).intersection(sub)
    tokens = net.prefix.tolist() + toks + [base.v.EOS[0]]
    tokens += [base.v.MASK] * (-len(tokens) % base.v.BLOCK)
    ids = net.prefix.new_tensor(tokens)[None].repeat(3, 1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, sub + pred] = True
    mask[1, sub] = True
    mask[2, pred] = True
    targets = ids[mask].clone()
    ids[mask] = base.v.MASK
    logits = net.denoise(ids, visual.expand(3, -1, -1).contiguous(), mask)
    lp = logits.log_softmax(-1).gather(1, targets[:, None]).flatten()
    joint, sub_last, pred_last = lp.split([len(sub) + len(pred), len(sub), len(pred)])
    sub0, pred0 = joint.split([len(sub), len(pred)])
    return dict(
        parallel=float((sub0.mean() + pred0.mean()) / 2),
        subject_first=float((sub0.mean() + pred_last.mean()) / 2),
        predicate_first=float((pred0.mean() + sub_last.mean()) / 2),
    )


def correct_set(row):
    raw = base.array(row["paths"][2], "RGB")[:, :, 0]
    found = {k for k, s in zip(OBJS, (128, 255)) if np.any(raw == s)}
    if len(found) == 2:
        return "both"
    return next(iter(found)) if found else "none"


@torch.inference_mode()
def evaluate(net, split, rows):
    probs = probabilities(split)
    marks = read(OUT / (split + "_predictions.json"))
    threshold = read(OUT / "router.json")["thresholds"]["p"]
    folder = DIR / split
    folder.mkdir(exist_ok=True)
    records = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for r in rows:
            n = r["name"]
            path = folder / (n + ".json")
            if not path.exists():
                a = read(OUT / (split + "_rows") / (n + ".json"))["arms"]["A"]
                opts = variants(a)
                eligible = bool(opts and marks[n]["p"] > threshold)
                sets = {arm: "both" for arm in SCHEMES}
                captions = {arm: a for arm in SCHEMES}
                scores = {}
                if eligible:
                    visual = net.visual_prefix(base.rgb(r)[None])[0]
                    p = np.clip(probs[n], 1e-5, 1 - 1e-5)
                    for label, subject in (
                        ("both", "some buildings and a road"),
                        ("road", "a road"),
                        ("building", "some buildings"),
                    ):
                        member = np.array([label in (o, "both") for o in OBJS])
                        vis = float(np.log(np.where(member, p, 1 - p)).mean())
                        scores[label] = {
                            k: v + 0.75 * vis
                            for k, v in branch_scores(net, visual, subject).items()
                        }
                        scores[label]["vision"] = 0.75 * vis
                    for arm in SCHEMES[1:]:
                        best = max(opts, key=lambda k: scores[k][arm])
                        if scores[best][arm] - scores["both"][arm] >= 0.5:
                            sets[arm] = best
                            captions[arm] = opts[best]
                save(
                    path,
                    dict(name=n, eligible=eligible, sets=sets, captions=captions, scores=scores),
                )
            records.append(read(path))
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    truth = {r["name"]: correct_set(r) for r, x in zip(rows, records) if x["eligible"]}
    scores = {}
    summary = {}
    for arm in SCHEMES:
        hyp = {x["name"]: [base.normalize(x["captions"][arm])] for x in records}
        val, each = base.Cider().compute_score(refs, hyp)
        scores[arm] = np.array(each) * 100
        summary[arm] = dict(
            CIDEr=float(val) * 100,
            eligible=len(truth),
            exact_changed_class_set=sum(
                x["sets"][arm] == truth[x["name"]] for x in records if x["eligible"]
            ),
            edited=sum(x["captions"][arm] != x["captions"]["A"] for x in records),
        )
    rng = np.random.default_rng(144)
    ix = rng.integers(0, len(rows), size=(2000, len(rows)))
    paired = {}
    for other in ("A", "vision", "parallel", "subject_first"):
        d = scores["predicate_first"] - scores[other]
        paired["predicate_first-" + other] = dict(
            delta=float(d.mean()), CI95=np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist()
        )
    save(DIR / (split + "_summary.json"), dict(n=len(rows), arms=summary, paired=paired))
    print(split, summary, flush=True)


def main():
    DIR.mkdir(exist_ok=True)
    from pathlib import Path

    protocol = dict(
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        motivation="after ABCD and 661-pair development results, before inspection of official test results",
        selection="native compound subject naming distinct road and building before a supported appearance verb, high trained scene probability",
        arms=SCHEMES,
        threshold=0.5,
        vision_weight=0.75,
        slot_score="mean subject and predicate log probabilities, equal total weight",
        comparison="same RGB features, three fixed possible object sets, shared candidates and visual priors; subject_first and predicate_first have equal number of masked evaluations; constrained scoring is not native free generation",
        accuracy="exact match to pixel change class set over all eligible images; labels used only after decisions",
    )
    file = DIR / "protocol.json"
    if file.exists():
        assert read(file) == json.loads(json.dumps(protocol))
    save(file, protocol)
    net = checkpoint()
    data = base.v.load_rows(base.ROOT / "data")
    val = set(read(base.W / "evidence/protocol.json")["main_ids"])
    for split in ("val", "test"):
        save(DIR / "progress.json", dict(stage=split))
        evaluate(net, split, [r for r in data[split] if split == "test" or r["name"] in val])
    save(DIR / "progress.json", dict(stage="complete"))


if __name__ == "__main__":
    main()
