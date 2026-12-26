"""Scoring functions also usable with predictions from another agent harness."""

import math


def rate(values):
    n = len(values)
    k = sum(values)
    return {"matched": k, "total": n, "rate": k / n if n else None}


def agreement(rows, predictions):
    """One prediction vector per input. Ordinary first, then the scheduled interventions."""
    ordinary, errors, all_swaps, changed, correct = [], [], [], [], []
    for row, answers in zip(rows, predictions, strict=True):
        if not answers:
            raise ValueError("missing ordinary prediction")
        ordinary.append(answers[0] == row["model"])
        correct.append(row["truth"] == row["model"])
        if not correct[-1]:
            errors.append(ordinary[-1])
        for test, answer in zip(row["tests"], answers[1:], strict=True):
            all_swaps.append(test["model"] == answer)
            if test["model"] != row["model"]:
                changed.append(all_swaps[-1])
    if not ordinary:
        raise ValueError("empty evaluation split")
    return dict(
        ordinary=rate(ordinary),
        mistakes=rate(errors),
        interventions=rate(all_swaps),
        changed=rate(changed),
        model_accuracy=rate(correct),
    )


def loss(metrics, size_bytes, weight, penalty):
    if not (
        math.isfinite(penalty) and penalty >= 0 and 0 <= weight <= 1 and size_bytes >= 0
    ):
        raise ValueError("invalid scoring configuration")
    ordinary = metrics["ordinary"]["rate"]
    post = metrics["interventions"]["rate"]
    if weight and post is None:
        raise ValueError("missing intervention results")
    return (
        (1 - weight) * (1 - ordinary)
        + weight * (1 - (post or 0))
        + size_bytes / 1024 * penalty
    )


def repair(rows, choices):
    fixed = broken = edits = 0
    for r, a in zip(rows, choices, strict=True):
        if a not in r["actions"]:
            raise ValueError("unknown action")
        before = r["model"] == r["truth"]
        after = r["actions"][a] == r["truth"]
        fixed += int(after and not before)
        broken += int(before and not after)
        edits += a != "none"
    return dict(
        corrected=fixed,
        introduced=broken,
        net=fixed - broken,
        edits=edits,
        total=len(rows),
    )
