"""Generate real, paired alternatives with matched facts and slot-decoding budgets."""

import argparse
import time

import numpy as np
import torch
from runners.captioning.crossfit.crossfit import HERE, bucket
from runners.captioning.facts.decoders import Gate, Vocabulary, instrument, run
from runners.captioning.facts.features import OUT as PREVIOUS
from runners.captioning.facts.features import base, checkpoint, read, save
from runners.captioning.facts.value_gate import ordered_views, score_claim
from runners.captioning.facts.verifier import ACT_RX, ACTS, OBJS, facts


def atom(obj, act):
    return f"a {obj} was {act}."


class FactSlots:
    """Two masks in a common attention block, placed in a short factual clause."""

    def __init__(self, net):
        self.net = net
        encode = lambda t: net.tok.encode(t, add_special_tokens=False)
        self.ids = [[encode(" " + w) for w in ws] for ws in (OBJS, ACTS)]
        assert all(len(v) == 1 for group in self.ids for v in group), self.ids
        self.ids = [[v[0] for v in group] for group in self.ids]
        for start in (
            "a",
            "here a",
            "in the area a",
            "in this image pair a",
            "in these two satellite images a",
        ):
            ids = encode(start + " road was added.")
            obj, act = ids.index(self.ids[0][0]), ids.index(self.ids[1][0])
            pos = [len(net.prefix) + obj, len(net.prefix) + act]
            if pos[0] // base.v.BLOCK == pos[1] // base.v.BLOCK:
                break
        else:
            raise RuntimeError("factual slots must see one another")
        tokens = net.prefix.tolist() + ids + [base.v.EOS[0]]
        tokens += [base.v.MASK] * (-len(tokens) % base.v.BLOCK)
        self.tokens, self.pos = net.prefix.new_tensor(tokens), pos
        self.tokens[pos] = base.v.MASK
        self.frame = start + " [object] was [action]."

    def passes(self, vis, prior, name):
        net, pos, ids = self.net, self.pos, self.ids
        x = self.tokens[None].clone()
        flags = torch.zeros_like(x, dtype=torch.bool)
        flags[:, pos] = True
        raw = net.denoise(x, vis, flags)
        po = np.array(prior["objects"]).clip(0.001, 0.999)
        pa = np.array(prior["actions"]).clip(0.001, 0.999)
        mix = po / po.sum()

        def combine(lm, visual):
            z = lm.float().cpu().numpy() + np.log(visual)
            v = np.exp(z - z.max())
            return v / v.sum()

        o = combine(raw[0, ids[0]], mix)
        a = combine(raw[1, ids[1]], mix @ pa)
        oi, ai = int(o.argmax()), int(a.argmax())

        cond = x.expand(2, -1).clone()
        cond[0, pos[0]], cond[1, pos[1]] = ids[0][oi], ids[1][ai]
        flags = torch.zeros_like(cond, dtype=torch.bool)
        flags[0, pos[1]], flags[1, pos[0]] = True, True
        nxt = net.denoise(cond, vis.expand(2, -1, -1), flags)
        self.audit_logits = [
            raw[0, ids[0]].tolist(),
            raw[1, ids[1]].tolist(),
            nxt[0, ids[1]].tolist(),
            nxt[1, ids[0]].tolist(),
        ]
        oa = (oi, int(combine(nxt[0, ids[1]], pa[oi]).argmax()))
        ao = (int(combine(nxt[1, ids[0]], mix * pa[:, ai]).argmax()), ai)

        entropy = lambda p: float(-(p * np.log(p.clip(1e-12))).sum() / np.log(len(p)))
        eo, ea = entropy(o), entropy(a)
        timed = oa if ea >= eo else ao
        random = (oa, ao)[bucket(name, "matched-order", 2)]
        choices = dict(
            parallel=(oi, ai), object_first=oa, action_first=ao, timed=timed, random=random
        )
        return {k: (OBJS[i], ACTS[j]) for k, (i, j) in choices.items()}, [eo, ea], int(ea >= eo)


def selected(split, data):
    rows = data[split if split != "cal" else "val"]
    if split == "cal":
        rows = [r for r in rows if base.calibration(r["name"])]
    if split == "val":
        ids = set(read(base.W / "evidence/protocol.json")["main_ids"])
        rows = [r for r in rows if r["name"] in ids]
    return sorted(rows, key=lambda r: bucket(r["name"], "row-order", 2**40))


def native_cache(split, name):
    if split == "cal":
        return read(PREVIOUS / "value_gate" / split / (name + ".json"))["A"]
    if split in ("val", "test"):
        return read(PREVIOUS / (split + "_rows") / (name + ".json"))["arms"]["A"]
    return None


def generate(net, vocab, scope, fn, slots, vis, row, prior, split, original):
    name = row["name"]

    def caption(seed=None):
        gate = Gate("plain", name, prior, False, vocab, len(net.prefix))
        prefix = (
            None
            if seed is None
            else torch.cat(
                [net.prefix, net.prefix.new_tensor(net.tok.encode(seed, add_special_tokens=False))]
            )
        )
        return run(net, vis, scope, fn, gate, prefix)

    if original is None:
        original = caption()
    result = dict(
        name=name, original=original, prior=prior, choices={}, candidates={}, entropy=[], order=None
    )
    stable = base.normalize(original) in base.STABLE
    negative_sample = split == "train" and bucket(name, "low-evidence-control", 5) == 0
    if not stable or (prior["p"] < 0.08 and not negative_sample):
        return result
    choices, entropy, order = slots.passes(vis, prior, name)
    if split != "train":
        result["slot_logits"] = slots.audit_logits
    choices["vision"] = (prior["obj"], prior["act"])
    views = ordered_views(net, base.rgb(row)[None])
    candidates = {}
    result.update(entropy=entropy, order=order, frame=slots.frame)
    for obj, act in sorted(set(choices.values())):
        i, j = OBJS.index(obj), ACTS.index(act)
        seed = {
            "added": "a new " + obj,
            "removed": "a " + obj + " was removed",
            "expanded": "a " + obj + " was expanded",
        }[act]
        concise = atom(obj, act)
        draft = caption(seed)
        natural = draft if facts(draft) == ({obj}, {act}) else concise
        for style, text in (("natural", natural), ("concise", concise)):
            if text not in candidates:
                o = score_claim(net, views, text, base.v.OBJECTS[obj])
                a = score_claim(net, views, text, ACT_RX[j])
                features = [
                    prior["p"],
                    prior["objects"][i],
                    prior["actions"][i][j],
                    (o[0] + a[0]) / 2,
                    o[0] - (o[1] + o[2]) / 2,
                    a[0] - (a[1] + a[2]) / 2,
                    a[0] - a[3],
                    abs(o[1] - o[2]),
                    float(i),
                    float(j == 1),
                    float(j == 2),
                    *entropy,
                    len(text.split()),
                    float(text == concise),
                ]
                assert np.isfinite(features).all()
                candidates[text] = dict(x=features, obj=obj, act=act)
            for mode, pair in choices.items():
                if pair == (obj, act):
                    result["choices"][mode + "_" + style] = text
    result["candidates"] = candidates
    return result


@torch.inference_mode()
def worker(split, shard, workers):
    torch.set_num_threads(2)
    data = base.v.load_rows(base.ROOT / "data")
    rows = selected(split, data)[shard::workers]
    priors = read(HERE / (("val" if split == "cal" else split) + "_priors.json"))
    net = checkpoint()
    vocab, slots = Vocabulary(net), FactSlots(net)
    scope, fn = instrument()
    folder = HERE / (split + "_pairs")
    folder.mkdir(exist_ok=True)
    started = time.monotonic()
    fresh = eligible = done = 0
    for offset in range(0, len(rows), 16):
        group = rows[offset : offset + 16]
        missing = [r for r in group if not (folder / (r["name"] + ".json")).exists()]
        originals = {r["name"]: native_cache(split, r["name"]) for r in missing}
        needs = [
            r
            for r in missing
            if originals[r["name"]] is None
            or (
                base.normalize(originals[r["name"]]) in base.STABLE
                and priors[r["name"]]["p"] >= 0.08
            )
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            visuals = {}
            if needs:
                vs = net.visual_prefix(torch.stack([base.rgb(r) for r in needs]))[0]
                visuals = dict(zip([r["name"] for r in needs], vs.split(1)))
            for r in missing:
                n = r["name"]
                rec = generate(
                    net, vocab, scope, fn, slots, visuals.get(n), r, priors[n], split, originals[n]
                )
                save(folder / (n + ".json"), rec)
                fresh += 1
        done += len(group)
        eligible += sum(bool(read(folder / (r["name"] + ".json"))["choices"]) for r in group)
        save(
            HERE / f"progress_{split}_{shard}.json",
            dict(
                done=done,
                total=len(rows),
                fresh=fresh,
                candidate_scenes=eligible,
                elapsed=time.monotonic() - started,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("train", "cal", "val", "test"))
    parser.add_argument("shard", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    worker(args.split, args.shard, args.workers)
