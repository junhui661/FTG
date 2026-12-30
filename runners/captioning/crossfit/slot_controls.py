"""Factor the second-step benefit into new LM evidence and conditional visual priors."""

import argparse
import time

import numpy as np
import torch
from runners.captioning.crossfit.crossfit import HERE
from runners.captioning.crossfit.evaluate_value import (
    BUDGETS,
    compare,
    exact,
    load,
    options,
    per_image,
    precommit,
    predict,
)
from runners.captioning.crossfit.paired import atom
from runners.captioning.facts.decoders import Gate, Vocabulary, instrument, run
from runners.captioning.facts.features import base, checkpoint, read, save
from runners.captioning.facts.verifier import ACTS, OBJS, facts, target


def factorial(prior, model, rec):
    o, a, na, no = map(np.asarray, rec["slot_logits"])
    mix = np.asarray(prior["objects"]).clip(0.001, 0.999)
    mix = mix / mix.sum()
    joint = np.asarray(prior["actions"]).clip(0.001, 0.999)
    marginal = mix @ joint
    oi = int((o + np.log(mix)).argmax())
    ai = int((a + np.log(marginal)).argmax())
    learned = int(np.argmax([0.0, *predict(precommit(rec), model["order"])]))
    result = {}
    for policy, order in (("timed", 1 if rec["order"] else 2), ("learned", learned)):
        for suffix, new_lm, new_prior in (
            ("none", False, False),
            ("prior", False, True),
            ("lm", True, False),
            ("both", True, True),
        ):
            i, j = oi, ai
            if order == 1:
                j = int(
                    ((na if new_lm else a) + np.log(joint[oi] if new_prior else marginal)).argmax()
                )
            elif order == 2:
                i = int(
                    (
                        (no if new_lm else o) + np.log(mix * joint[:, ai] if new_prior else mix)
                    ).argmax()
                )
            result[policy + "_" + suffix] = (OBJS[i], ACTS[j])
    return result


def matched_visuals(split, rows, recs, chosen, net):

    selected_names = {r["name"] for r in chosen}
    for shard in range(2):
        part = rows[shard::2]
        for first in range(0, len(part), 16):
            group = part[first : first + 16]
            if not any(r["name"] in selected_names for r in group):
                continue
            eligible = [
                r
                for r in group
                if split == "train"
                or (
                    base.normalize(recs[r["name"]]["original"]) in base.STABLE
                    and recs[r["name"]]["prior"]["p"] >= 0.08
                )
            ]
            visual = net.visual_prefix(torch.stack([base.rgb(r) for r in eligible]))[0]
            for row, v in zip(eligible, visual.split(1)):
                if row["name"] in selected_names:
                    yield row, v


@torch.inference_mode()
def main(split):
    rows, recs = load(split)
    frozen = read(HERE / "frozen_value.json")
    rules = frozen["rules"]
    threshold = min(v["matched"]["threshold"] for v in rules.values())
    opts = {n: options(r, frozen["model"]) for n, r in recs.items()}
    selected = [r for r in rows if opts[r["name"]][1].get("matched", -1e12) >= threshold]
    net = checkpoint()
    vocab = Vocabulary(net)
    scope, fn = instrument()
    folder = HERE / (split + "_factorial_rows")
    folder.mkdir(exist_ok=True)
    audits = {}
    started = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for index, (row, vis) in enumerate(matched_visuals(split, rows, recs, selected, net)):
            n = row["name"]
            path = folder / (n + ".json")
            if not path.exists():
                rec = recs[n]
                choices = factorial(rec["prior"], frozen["model"], rec)
                texts = {}
                for key, caption in rec["choices"].items():
                    if key.endswith("_natural"):
                        c = rec["candidates"][caption]
                        texts[c["obj"], c["act"]] = caption
                for obj, act in sorted(set(choices.values()) - set(texts)):
                    seed = {
                        "added": "a new " + obj,
                        "removed": "a " + obj + " was removed",
                        "expanded": "a " + obj + " was expanded",
                    }[act]
                    prefix = torch.cat(
                        [
                            net.prefix,
                            net.prefix.new_tensor(net.tok.encode(seed, add_special_tokens=False)),
                        ]
                    )
                    gate = Gate("plain", n, rec["prior"], False, vocab, len(net.prefix))
                    draft = run(net, vis, scope, fn, gate, prefix)
                    texts[obj, act] = draft if facts(draft) == ({obj}, {act}) else atom(obj, act)
                resolved = {arm: texts[pair] for arm, pair in choices.items()}
                for arm, source in (
                    ("timed_none", "parallel"),
                    ("timed_both", "timed"),
                    ("learned_both", "learned_order"),
                ):
                    assert resolved[arm] == opts[n][0][source], (
                        n,
                        arm,
                        resolved[arm],
                        opts[n][0][source],
                    )
                save(path, resolved)
            audits[n] = read(path)
            save(
                HERE / f"progress_factorial_{split}.json",
                dict(done=index + 1, total=len(selected), elapsed=time.monotonic() - started),
            )
    names = [r["name"] for r in rows]
    refs = {r["name"]: [base.normalize(t) for t in r["captions"]] for r in rows}
    change = np.array([r["changed"] for r in rows], bool)
    tru = [target(r) if r["changed"] else None for r in rows]
    arms = [
        pol + "_" + cond for pol in ("timed", "learned") for cond in ("none", "prior", "lm", "both")
    ]
    ix = np.random.default_rng(2629).integers(len(names), size=(2000, len(names)))
    report = {}
    for budget in BUDGETS:
        cap = str(budget)
        threshold = rules[cap]["matched"]["threshold"]
        caps, stats, vs, hit = {}, {}, {}, {}
        for arm in arms:
            caps[arm] = {
                n: (
                    audits[n][arm]
                    if n in audits and opts[n][1]["matched"] >= threshold
                    else recs[n]["original"]
                )
                for n in names
            }
            vs[arm] = np.array(list(per_image(refs, caps[arm]).values()))
            stable = np.array([base.normalize(t) in base.STABLE for t in caps[arm].values()])
            hit[arm] = np.array(
                [
                    t is not None and facts(caps[arm][n]) == ({t[0]}, {t[1]})
                    for n, t in zip(names, tru)
                ]
            )
            stats[arm] = dict(
                CIDEr=float(vs[arm].mean()),
                hits=int(hit[arm].sum()),
                fact_total=sum(t is not None for t in tru),
                misses=int((stable & change).sum()),
                stable_false=int((~stable & ~change).sum()),
            )
        diffs = {}
        for pol in ("timed", "learned"):
            for hi, lo in (("both", "prior"), ("lm", "none"), ("both", "none"), ("prior", "none")):
                a, b = pol + "_" + hi, pol + "_" + lo
                w, l = int((hit[a] & ~hit[b]).sum()), int((~hit[a] & hit[b]).sum())
                diffs[a + "-" + b] = dict(
                    **compare(vs[a], vs[b], ix),
                    wins=w,
                    losses=l,
                    paired_p=exact(w, l),
                    changed_texts=sum(caps[a][n] != caps[b][n] for n in names),
                )
        report[cap] = dict(arms=stats, paired=diffs)
    save(
        HERE / f"{split}_factorial.json",
        dict(
            budgets=report,
            redecoded=len(selected),
            replay_mismatches={
                a: sum(audits[n][a] != opts[n][0][arm] for n in audits)
                for a, arm in (
                    ("timed_none", "parallel"),
                    ("timed_both", "timed"),
                    ("learned_both", "learned_order"),
                )
            },
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("val", "test"))
    main(ap.parse_args().split)
