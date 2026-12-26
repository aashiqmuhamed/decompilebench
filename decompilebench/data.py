"""Generate inputs locally. The operator retains validation/test examples and transfer data."""

import random

TASKS = ("induction", "lookup", "gemma-add", "qwen-max", "bias-in-bios")


def language_inputs(rng, task, n, seen):
    def draw():
        for _ in range(100000):
            if task == "gemma-add":
                x = [rng.randrange(100000, 1000000) for _ in range(2)]
                key = tuple(sorted(x))
            else:
                x = rng.choices(range(10), k=6)
                order = sorted(set(x))
                key = tuple(order.index(v) for v in x)
            if key not in seen:
                seen.add(key)
                return x
        raise ValueError("ran out of distinct input groups")

    for _ in range(n):
        x = draw()
        yield {
            "x": x,
            "truth": sum(x) if task == "gemma-add" else max(x),
            "donors": {"change": draw()} if task == "gemma-add" else {},
            "tests": [],
        }


def calibration(rows, sites):
    """Single-head effects only, never the held-out joint-swap outcomes."""
    out = []
    for r in rows:
        effects = {
            next(iter(t["swap"])): t["shift"] for t in r["tests"] if len(t["swap"]) == 1
        }
        out.append(
            {
                "x": r["x"],
                "donor": r["donors"]["change"],
                "effects": {h: effects[h] for h in sites},
            }
        )
    return out


def prepare(task, seed, quick=False, reuse=False, device="cpu"):
    rng = random.Random(seed)
    seen = set()
    if reuse and task not in ("induction", "gemma-add"):
        raise ValueError("reuse is available for induction and gemma-add")
    if task == "bias-in-bios":
        from . import bios

        return bios.prepare(seed, quick, device)
    counts = {
        "induction": (32, 128, 512),
        "lookup": (96, 32, 512),
        "gemma-add": (5099, 1000, 1000),
        "qwen-max": (512, 512, 1024),
    }
    sizes = (32, 16, 32) if quick else counts[task]
    if quick and task in ("gemma-add", "qwen-max"):
        sizes = (8, 4, 8)
    splits = dict(zip(("train", "validation", "test"), sizes))
    if reuse:
        splits.update(
            dict(
                zip(
                    ("repair_train", "repair_validation", "repair_test"),
                    (sizes if task == "gemma-add" else (128, 64, 256))
                    if quick
                    else ((768, 256, 4096) if task == "gemma-add" else (256, 64, 256)),
                )
            )
        )
    if task in ("induction", "lookup"):
        from . import tiny

        rows = {k: tiny.examples(rng, task, n, seen) for k, n in splits.items()}
        if task == "lookup":
            rows["cal"] = tiny.examples(rng, task, 32, seen)
            rows["transfer"] = tiny.examples(rng, task, sizes[-1], seen)
        steps = 1800 if task == "lookup" else 450
        source = tiny.train(task, 1, steps, seen)
        for k in splits:
            tiny.observe(
                source, rows[k], heldout=k == "test", repair=k.startswith("repair")
            )
        meta = {
            "architecture": "tiny-2x2",
            "steps": steps,
            "source_seed": 1,
            "torch": str(tiny.torch.__version__),
        }
        sites = list(tiny.HEADS)
        if task == "lookup":
            target = tiny.train(task, 2, steps, seen)
            tiny.observe(target, rows["cal"])
            tiny.observe(target, rows["transfer"], heldout=True)
            meta["target_seed"] = 2
            rows["source_calibration"] = calibration(rows["train"][:32], sites)
            rows["target_calibration"] = calibration(rows.pop("cal"), sites)
        else:
            rows["source_calibration"] = []
    else:
        from .lm import LanguageModel

        target = LanguageModel(task, device)
        sites = target.sites
        rows = {}
        for k, n in splits.items():
            data = language_inputs(rng, task, n, seen)
            rows[k] = [
                target.observe(r, rng, repair=k.startswith("repair")) for r in data
            ]
        rows["source_calibration"] = []
        meta = target.meta
    weight = {"induction": 0.5, "lookup": 0.5, "gemma-add": 2 / 3, "qwen-max": 0.0}[
        task
    ]
    rows["config"] = {
        "task": task,
        "profile": "smoke" if quick else "full",
        "counts": dict(zip(("train", "validation", "test"), sizes)),
        "sites": sites,
        "weight": weight,
        "penalty": 0.001 if task == "induction" else 0.0001,
        "model": meta,
    }
    return rows
