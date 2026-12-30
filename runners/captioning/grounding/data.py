"""Official LEVIR-MCI splits, RGB pairs, mask classes and grounded caption spans."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label as components

SIZES = {"train": 6815, "val": 1333, "test": 1929}
OBJECTS = {
    "building": r"\b(?:buildings?|houses?|villas?|warehouses?|apartments?)\b",
    "road": r"\b(?:roads?|streets?|highways?|freeways?|expressways?)\b",
}
DIRECT = r"\b(?:new(?:ly)?|built|constructed|appeared|added|extended|widened|demolished|removed|disappeared|replaced|expanded)\b"


def load_rows(root):
    docs = [
        f
        for f in Path(root).rglob("*.json")
        if f.name.lower() == "levircccaptions.json" and "__MACOSX" not in f.parts
    ]
    assert len(docs) == 1, docs
    doc = docs[0]
    records = {s: [] for s in SIZES}
    seen = set()
    for r in json.loads(doc.read_text(encoding="utf-8"))["images"]:
        split = r["split"]
        name = Path(r["filename"]).name
        base = doc.parent / "images" / split
        if not base.is_dir():
            base = doc.parent / split
        paths = [base / key / name for key in ("A", "B", "label")]
        caps = [re.sub(r"\s+([.,;?!])", r"\1", " ".join(s["raw"].split())) for s in r["sentences"]]
        assert (
            len(caps) == 5 and all(caps) and name not in seen and all(p.is_file() for p in paths)
        ), (split, name, paths)
        seen.add(name)
        assert r["changeflag"] in (0, 1)
        records[split].append(
            dict(name=name, paths=paths, captions=caps, changed=bool(r["changeflag"]))
        )
    assert {s: len(v) for s, v in records.items()} == SIZES
    return records


def array(path, mode):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def sample(row):
    a, b, label = row["paths"]
    pair = np.stack([array(f, "RGB") for f in (a, b)])
    mask = array(label, "RGB")[:, :, 0]
    assert pair.shape[1:3] == mask.shape
    assert np.isin(mask, [0, 128, 255]).all(), np.unique(mask)
    classes = np.where(mask == 255, 2, mask == 128).astype(np.int64)
    return torch.from_numpy(pair).permute(0, 3, 1, 2), torch.from_numpy(classes)


def identify_classes(train):

    ids = {"road": 1, "building": 2}
    counts = {key: Counter() for key in OBJECTS}
    for row in train:
        found = {
            k for k, rx in OBJECTS.items() if any(re.search(rx, t, re.I) for t in row["captions"])
        }
        if len(found) != 1:
            continue
        mask = array(row["paths"][2], "RGB")[:, :, 0]
        labels = set(np.unique(mask)) - {0}
        if len(labels) == 1:
            raw = labels.pop()
            assert raw in (128, 255)
            counts[found.pop()][1 if raw == 128 else 2] += 1
    for key, c in counts.items():
        label, n = c.most_common(1)[0]
        assert label == ids[key], (key, c)
    return ids, {k: dict(v) for k, v in counts.items()}


def evidence(text, mask, ids):
    if re.search(r"\b(?:no|not|unchanged|same|neither|without)\b", text, re.I):
        return [], None
    objects = [(key, list(re.finditer(rx, text, re.I))) for key, rx in OBJECTS.items()]
    objects = [(k, m) for k, m in objects if m]
    if len(objects) != 1:
        return [], None
    key, matches = objects[0]
    image, number = components((mask == ids[key]).numpy())
    sizes = np.bincount(image.ravel(), minlength=number + 1)
    choices = [j for j in range(1, number + 1) if sizes[j] >= 8]
    if not choices:
        return [], None

    location = False
    for pattern, axis, low in (
        (r"\b(left|west)\b", 1, True),
        (r"\b(right|east)\b", 1, False),
        (r"\b(top|upper|north)\b", 0, True),
        (r"\b(bottom|lower|south)\b", 0, False),
    ):
        if re.search(pattern, text, re.I):
            location = True
            choices = [
                j
                for j in choices
                if (np.where(image == j)[axis].mean() / image.shape[axis] < 0.5) == low
            ]
    plural = any(m.group().lower().endswith("s") for m in matches)
    if not choices or (len(choices) > 1 and (location or not plural)):
        return [], None
    target = torch.from_numpy(np.isin(image, choices))
    spans = [m.span() for m in matches]

    for d in re.finditer(DIRECT, text, re.I):
        if len(choices) > 1:
            break
        for m in matches:
            left, right = sorted([d.start(), m.start()])
            between = text[left:right]
            if len(between.split()) <= 5 and not re.search(
                r"[,.;:]|\b(?:and|while|but)\b", between, re.I
            ):
                spans.append(d.span())
                break
    return spans, target


def background_mask(target, classes, rng):
    ys, xs = np.where(target.numpy())
    h, w = target.shape
    yy, xx = ys - ys.min(), xs - xs.min()
    for _ in range(48):
        y = yy + rng.randrange(h - int(yy.max()))
        x = xx + rng.randrange(w - int(xx.max()))
        if not np.any(classes.numpy()[y, x]):
            out = torch.zeros_like(target)
            out[y, x] = True
            assert out.sum() == target.sum()
            return out
    return None
