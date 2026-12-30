import numpy as np
import torch
from models.ftg import commit_mask
from runners.captioning.crossfit.crossfit import bucket
from runners.captioning.crossfit.evaluate_value import predict, regress
from runners.captioning.events.event_policy import fit_logit, proba, view
from runners.captioning.facts.features import base


def combine(low, high):
    return np.column_stack(
        (low, high, high[:, 0] - low[:, 0], high[:, 3:7].max(1) - low[:, 3:7].max(1))
    )


def upper_cut(scores, neg, budget):
    tail = np.sort(scores[neg])[::-1]
    if not len(tail) or budget >= len(tail):
        return float("-inf")
    return float(np.nextafter(tail[budget], np.inf))


def gain_inputs(low, p):
    return np.column_stack((low, p, p * (1 - p)))


def train_gain(names, mat, y):

    low, high = mat["coarse"], mat["zoom"]
    folds = np.array([bucket(n, "scene-ftg-gain", 5) for n in names])
    probability = np.empty(len(y))
    payoff = np.zeros(len(y))
    eligible = np.zeros(len(y), bool)
    for f in range(5):
        fit = folds != f
        hold = ~fit
        co = fit_logit(low[fit], y[fit])
        zoom = fit_logit(high[fit], y[fit])
        p = proba(low[hold], co)
        probability[hold] = p
        negatives = y[fit] == 0
        cut = upper_cut(proba(low[fit], co), negatives, int(0.005 * negatives.sum()))
        hi_cut = upper_cut(proba(high[fit], zoom), negatives, int(0.01 * negatives.sum()))
        eligible[hold] = p < cut
        payoff[hold] = (proba(high[hold], zoom) >= hi_cut) * np.where(y[hold], 1.0, -2.0)
    return regress(
        gain_inputs(low, probability)[eligible],
        payoff[eligible],
        np.ones(eligible.sum()),
    )


def route(names, low, rule, policy):
    """Accept strong global changes, then allocate a review budget using only global evidence."""
    p = proba(low, rule["coarse"])
    direct = p >= rule["direct_cut"]
    proposed = torch.from_numpy(~direct)
    conf = torch.from_numpy(1 - p)
    frag = torch.from_numpy(p > 0.01)
    gain = torch.tensor(
        [float(np.asarray(predict(row, rule["gain"])).item()) for row in gain_inputs(low, p)]
    )
    cap = int(rule["review_fraction"] * len(names))
    keep = commit_mask(proposed, frag, conf, 1.0, review_gain=gain, max_deferrals=cap)
    deferred = proposed & ~keep
    if policy != "ftg":
        k = int(deferred.sum())
        if policy == "uncertainty":
            priority = torch.from_numpy(1.0 - np.abs(2 * p - 1) + 1e-10)
        elif policy == "random":
            priority = torch.tensor(
                [1.0 + bucket(n, "equal-cost-review", 2**30) / 2**30 for n in names],
                dtype=torch.float64,
            )
        else:
            raise ValueError(policy)
        keep = commit_mask(proposed, frag, conf, 1.0, review_gain=priority, max_deferrals=k)
        deferred = proposed & ~keep
        assert int(deferred.sum()) == k
    return direct, deferred.numpy()


def resolve(captions, low_by_name, rule, acquire_zoom, describe_changes, policy="ftg"):
    """acquire_zoom and describe_changes are lazy batched callbacks keyed by scene name."""
    names = sorted(n for n, t in captions.items() if base.normalize(t) in base.STABLE)
    result = captions.copy()
    if not names:
        return result, dict(residual=0, direct=[], reviewed=[], rescued=[])
    low = np.array([low_by_name[n] for n in names])
    direct, review = route(names, low, rule, policy)
    reviewed = [n for n, use in zip(names, review) if use]
    promoted = [n for n, use in zip(names, direct) if use]
    rescued = []
    if reviewed:
        fresh = acquire_zoom(reviewed)
        if set(fresh) != set(reviewed):
            raise ValueError("incomplete zoom evidence")
        hi = np.array([view(fresh[n]) for n in reviewed])
        score = proba(combine(low[review], hi), rule["zoom"])
        rescued = [n for n, s in zip(reviewed, score) if s >= rule["zoom_cuts"][policy]]
    needed = promoted + rescued
    if needed:
        updates = describe_changes(needed)
        if set(updates) != set(needed) or any(
            base.normalize(t) in base.STABLE for t in updates.values()
        ):
            raise ValueError("incomplete change caption outputs")
        result.update(updates)
    return (
        result,
        dict(residual=len(names), direct=promoted, reviewed=reviewed, rescued=rescued),
    )
