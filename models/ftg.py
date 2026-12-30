"""Shared FTG commit decision. All signals must be available before acquiring evidence."""

from operator import index

import torch


def commit_mask(proposed, fragile, confidence, threshold, *, review_gain=None, max_deferrals=None):

    if proposed.ndim != 1 or proposed.shape != fragile.shape or proposed.shape != confidence.shape:
        raise ValueError(
            "expected aligned, one-dimensional proposal, fragility and confidence tensors"
        )
    if proposed.dtype != torch.bool or fragile.dtype != torch.bool:
        raise TypeError("proposal and fragility must be boolean masks")
    if isinstance(threshold, torch.Tensor) and threshold.ndim and threshold.shape != proposed.shape:
        raise ValueError("use a scalar threshold or one threshold per proposal")
    defer = proposed & fragile & (confidence < threshold)
    if review_gain is not None:
        if review_gain.shape != proposed.shape:
            raise ValueError("expected one review gain per proposal")
        defer = defer & (review_gain > 0) & torch.isfinite(review_gain)
    if max_deferrals is not None:
        budget = index(max_deferrals)
        if budget < 0:
            raise ValueError("max_deferrals must be nonnegative")
        priority = review_gain if review_gain is not None else -confidence
        candidates = torch.where(defer)[0]
        order = torch.argsort(priority[candidates], descending=True, stable=True)
        defer = torch.zeros_like(defer)
        defer[candidates[order[:budget]]] = True
    return proposed & ~defer


def token_commits(proposed, confidence, digit, duplicate, tau_digit, tau_duplicate=None, **options):
    threshold = tau_digit
    if tau_duplicate is not None:

        threshold = torch.where(
            duplicate,
            torch.full_like(confidence, tau_duplicate),
            torch.full_like(confidence, tau_digit),
        )
        threshold = torch.where(
            digit & duplicate, torch.full_like(confidence, max(tau_digit, tau_duplicate)), threshold
        )
    return commit_mask(proposed, digit | duplicate, confidence, threshold, **options)
