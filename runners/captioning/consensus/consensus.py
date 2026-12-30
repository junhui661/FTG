"""TF-IDF consensus over training-image captions and single-word location edits."""

import math
import re
from collections import Counter

import numpy as np
from runners.captioning.candidates.generate_candidates import grams
from runners.captioning.facts.features import base
from runners.captioning.reranking.visual_facts import claims
from scipy.sparse import csr_matrix


class TrainingConsensus:
    def __init__(self, rows):
        self.names = [r["name"] for r in rows]
        self.by_name = {n: i for i, n in enumerate(self.names)}
        captions = [[base.normalize(c) for c in r["captions"]] for r in rows]
        assert all(len(group) == 5 for group in captions)
        self.index = []
        self.idf = []
        self.unseen = math.log(len(rows) + 1.0)
        for order in range(4):
            freq = Counter()
            for group in captions:
                freq.update(set().union(*(grams(t)[order].keys() for t in group)))
            self.index.append({g: i for i, g in enumerate(freq)})
            self.idf.append(
                {g: math.log((len(rows) + 1) / (count + 0.5)) for g, count in freq.items()}
            )
        self.training = [t for group in captions for t in group]
        self.refs = self.encode(self.training)

    def encode(self, texts):
        matrices = []
        for n in range(4):
            cols = []
            data = []
            indptr = [0]
            for t in texts:
                wordgrams = grams(t)[n]
                weights = {g: c * self.idf[n].get(g, self.unseen) for g, c in wordgrams.items()}
                norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
                for g, w in weights.items():
                    j = self.index[n].get(g)
                    if j is not None:
                        cols.append(j)
                        data.append(w / norm)
                indptr.append(len(cols))
            matrices.append(
                csr_matrix(
                    (data, cols, indptr), shape=(len(texts), len(self.index[n])), dtype=np.float32
                )
            )
        return matrices

    def utilities(self, vectors, candidate_ids, lengths, neighbors, weights):
        ids = (np.asarray(neighbors)[:, None] * 5 + np.arange(5)).ravel()
        sim = (
            sum((a[candidate_ids] @ b[ids].T).toarray() for a, b in zip(vectors, self.refs)) * 0.25
        )
        ref_len = np.array([len(self.training[i].split()) for i in ids])
        penalty = np.exp(-(((lengths[:, None] - ref_len) / 6.0) ** 2) / 2.0)
        return (sim * penalty) @ np.repeat(weights / 5.0, 5)


SIDE = {
    "left": (0, -1, "right"),
    "right": (0, 1, "left"),
    "upper": (1, -1, "lower"),
    "lower": (1, 1, "upper"),
    "top": (1, -1, "bottom"),
    "bottom": (1, 1, "top"),
}
WORD = r"(?:left|right|upper|lower|top|bottom)"
LOCATION = re.compile(
    r"\b(?:on|in|at|to) (?:the )?("
    + WORD
    + r"(?: "
    + WORD
    + r")?)(?: (?:corner|side|part|portion))?(?: of (?:the )?(?:scene|image|picture|map|photo))?$"
)


def local_proposal(text, logits):
    """Bind one explicit scene-relative endpoint to one changed subject and one axis."""
    match = LOCATION.search(text)
    if not match:
        return None

    prefix = text[: match.start()]
    if re.search(
        r"\b(?:beside|near|along|between|behind|around|with|of the road|of the street|next to|both sides)\b",
        prefix,
    ):
        return None
    facts = claims(text)
    if len(facts) != 1:
        return None
    obj, _, x, y, _ = facts[0]
    best = None
    axes = set()
    for m in re.finditer(WORD, match.group(1)):
        word = m.group()
        axis, sign, alt = SIDE[word]
        if axis in axes or (x, y)[axis] != sign:
            return None
        axes.add(axis)
        a, b = (1, 2) if axis == 0 else (3, 4)
        margin = float(-sign * (logits[obj * 5 + b] - logits[obj * 5 + a]))
        start = match.start(1) + m.start()
        target = text[:start] + alt + text[start + len(word) :]
        candidate = dict(text=target, margin=margin, obj=obj, axis=axis, old_sign=sign)
        if best is None or margin > best["margin"]:
            best = candidate
    return best
