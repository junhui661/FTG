"""Train once, freeze on calibration, evaluate on the same reranked candidate sentences."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from runners.captioning.candidates.evaluate_candidates import metrics
from runners.captioning.candidates.generate_candidates import original_captions
from runners.captioning.candidates.visual_cache import load_features
from runners.captioning.crossfit.evaluate_value import compare
from runners.captioning.facts.features import base, read, save
from runners.captioning.reranking.run_rerank import references
from runners.captioning.reranking.visual_facts import OUT as RERANK
from runners.captioning.spatial.metrics import main as meteor
from runners.captioning.spatial.spatial_pairs import (
    OUT,
    infer,
    mark,
    score_caption,
    train,
)

VISUAL_WEIGHT = 0.07
FIXED = 0.035
GRID = (0.0, 0.015, 0.035, 0.07, 0.14)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def scored(split, model):
    raw = read(RERANK / f"{split}_pool.json")
    names, x = load_features(split)
    assert set(raw).issubset(names) and len(names) == len(set(names))
    locations = {n: i for i, n in enumerate(names)}
    logits = infer(model, x[[locations[n] for n in raw]]).cpu().numpy()
    evidence = dict(zip(raw, logits))
    assert {r["visual_donor"] for r in raw.values()} == set(raw)
    for n, r in raw.items():
        donor = r["visual_donor"]
        assert donor != n
        for key, source in (("pair", n), ("shuffled_pair", donor)):
            r[key] = [score_caption(t, evidence[source]) for t in r["options"]]
    return raw


def select(pool, old, w, shuffle_visual=False, shuffle_pair=False, use_visual=True):
    caps = old.copy()
    for n, r in pool.items():
        score = np.array(r["retrieval"])
        if use_visual:
            score += VISUAL_WEIGHT * np.array(r["shuffled_visual" if shuffle_visual else "visual"])
        score += w * np.array(r["shuffled_pair" if shuffle_pair else "pair"])
        assert np.isfinite(score).all()
        caps[n] = r["options"][int(score.argmax())]
    return caps


def calibrate(pool, old):
    ref, _ = references("cal", old)
    base_score = metrics(ref, select(pool, old, 0))[0]["CIDEr"]
    trials = []
    for w in GRID:
        genuine = metrics(ref, select(pool, old, w))[0]["CIDEr"]
        wrong = metrics(ref, select(pool, old, w, shuffle_pair=True))[0]["CIDEr"]

        trials.append(
            dict(
                weight=w,
                correct=genuine,
                wrong=wrong,
                objective=min(genuine - base_score, genuine - wrong),
            )
        )
    w = max(trials, key=lambda t: (t["objective"], -t["weight"]))["weight"]
    return dict(chosen=w, grid=trials, fixed=FIXED)


def evaluate(split, pool, rule):
    previous = read(RERANK / f"{split}_captions.json")
    old = previous["retrieval"]
    ref, truth = references(split, old)
    w = rule["chosen"]
    arms = {
        "retrieval": select(pool, old, 0, use_visual=False),
        "reranked": select(pool, old, 0),
        "visual_wrong": select(pool, old, 0, shuffle_visual=True),
        "pair_fixed": select(pool, old, FIXED),
        "pair_fixed_wrong_extra": select(pool, old, FIXED, shuffle_pair=True),
        "pair_fixed_wrong_all": select(pool, old, FIXED, shuffle_visual=True, shuffle_pair=True),
        "pair_calibrated": select(pool, old, w),
        "pair_calibrated_wrong_extra": select(pool, old, w, shuffle_pair=True),
        "pair_calibrated_wrong_all": select(pool, old, w, shuffle_visual=True, shuffle_pair=True),
    }
    assert (
        arms["retrieval"] == old
        and arms["reranked"] == previous["visual_fixed"]
        and arms["visual_wrong"] == previous["shuffled_visual_fixed"]
    )
    scores = {}
    per = {}
    for arm, caps in arms.items():
        assert set(ref) == set(caps)
        assert all((base.normalize(caps[n]) not in base.STABLE) == (n in pool) for n in ref)
        row, per[arm] = metrics(ref, caps)
        row["OA"] = float(100 * np.mean(np.array([n in pool for n in ref]) == truth))
        scores[arm] = row
    ix = np.random.default_rng(329).integers(len(ref), size=(2000, len(ref)))
    paired = {}
    for a, b in [
        ("reranked", "visual_wrong"),
        ("pair_fixed", "reranked"),
        ("pair_fixed", "pair_fixed_wrong_extra"),
        ("pair_fixed", "pair_fixed_wrong_all"),
        ("pair_calibrated", "reranked"),
        ("pair_calibrated", "pair_calibrated_wrong_extra"),
        ("pair_calibrated", "pair_calibrated_wrong_all"),
    ]:
        paired[a + "-" + b] = dict(
            **compare(per[a], per[b], ix), different=sum(arms[a][n] != arms[b][n] for n in ref)
        )
    gap = compare(
        per["pair_fixed"] - per["pair_fixed_wrong_all"], per["reranked"] - per["visual_wrong"], ix
    )
    save(OUT / f"{split}_refs.json", ref)
    save(OUT / f"{split}_captions.json", arms)
    save(
        OUT / f"{split}_metrics.json",
        dict(
            n=len(ref),
            routed=len(pool),
            arms=scores,
            paired=paired,
            change_in_correct_minus_wrong_CIDEr=gap,
        ),
    )


def pack():
    dest = OUT / "contrast_pairs_results.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for path in [*sorted(Path(__file__).parent.glob("*.py")), *sorted(OUT.glob("*.json"))]:
            if path.name != "status.json":
                archive.write(path, path.name)
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
    tmp.replace(dest)
    return dest


def run():
    from pycocoevalcap import meteor as meteor_package

    jar = Path(next(iter(meteor_package.__path__))) / "meteor-1.5.jar"
    assert jar.is_file() and (jar.parent / "data/paraphrase-en.gz").is_file()

    save(
        OUT / "protocol.json",
        dict(
            visual_weight=VISUAL_WEIGHT,
            fixed_extra=FIXED,
            secondary_grid=GRID,
            primary=[
                "fixed vs reranked",
                "fixed vs only new evidence permuted",
                "change in correct-minus-wrong CIDEr vs reranked",
            ],
            holdout="internal train scenes reserved for two-choice audit, then calibration, validation and previously used official test",
            hashes={
                str(p.name): filehash(p)
                for p in [
                    *sorted(Path(__file__).parent.glob("*.py")),
                    *[RERANK / f"{s}_pool.json" for s in ("cal", "val", "test")],
                ]
            },
        ),
    )
    model = train()
    mark("calibrating")
    rule = calibrate(scored("cal", model), original_captions("cal"))
    save(OUT / "frozen.json", rule)
    for split in ("val", "test"):
        mark("scoring " + split)
        evaluate(split, scored(split, model), rule)
    mark("standard METEOR")
    meteor(pack(), jar)
    pack()
    mark("complete")


if __name__ == "__main__":
    run()
