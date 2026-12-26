"""Trusted local evaluation. Only the operator should have access to the run directory."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .metrics import agreement, loss, repair


def encode(obj):
    return json.dumps(
        obj, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(encode(data))
    os.replace(f.name, path)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def setup(root, bundle, budget, seed):
    if budget < 1:
        raise ValueError("budget must be positive")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = root / "operator"
    private.mkdir()
    (root / "agent").mkdir()
    if "train_activations" in bundle:
        import numpy as np

        bundle = bundle.copy()
        matrix = bundle.pop("train_activations")
        if matrix.shape != (len(bundle["train"]), 2048):
            raise ValueError("training activation matrix has the wrong shape")
        path = root / "agent" / "activations.npy"
        np.save(path, matrix, allow_pickle=False)
        bundle["config"] = {
            **bundle["config"],
            "activations_sha256": digest(path.read_bytes()),
        }
    write(private / "bundle.json", bundle)
    config = {**bundle["config"], "budget": budget, "protocol": "0.1.0"}
    write(root / "agent" / "task.json", config)
    write(root / "agent" / "train.json", bundle["train"])
    write(root / "agent" / "calibration.json", bundle["source_calibration"])
    write(
        private / "state.json",
        {
            "budget": budget,
            "seed": seed,
            "bundle_sha256": digest(encode(bundle)),
            "search": [],
            "closed": False,
        },
    )
    return config


def load(root):
    state = read(root / "operator" / "state.json")
    raw = (root / "operator" / "bundle.json").read_bytes()
    if digest(raw) != state["bundle_sha256"]:
        raise ValueError("target data changed")
    return state, json.loads(raw)


def execute(code, rows, cal, sites, repairing):
    examples = (
        [{"x": r["x"], "truth": r["truth"]} for r in rows]
        if repairing
        else [
            {
                "x": r["x"],
                "donors": r["donors"],
                "patches": [p["swap"] for p in r["tests"]],
            }
            for r in rows
        ]
    )
    payload = encode(
        dict(examples=examples, calibration=cal, sites=sites, repair=repairing)
    )
    worker = Path(__file__).resolve().with_name("worker.py")
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "submission.py"
        script.write_bytes(code)
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(worker), str(script)],
            cwd=folder,
            env={
                "PATH": os.defpath,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    if result.returncode:
        raise ValueError("submission failed. Check your functions on the training set")
    output = json.loads(result.stdout)
    answers = output["answers"]
    if not isinstance(answers, list) or len(answers) != len(rows):
        raise ValueError("one result per input required")
    if not repairing:
        if any(
            not isinstance(a, list) or any(type(v) not in (int, str) for v in a)
            for a in answers
        ):
            raise ValueError("use Python integers or exact strings for answers")
    elif any(type(a) is not str for a in answers):
        raise ValueError("actions must be strings")
    return answers, output["sites"]


def evaluate(bundle, code, split, calibration=None):
    cfg = bundle["config"]
    repairing = split.startswith("repair_")
    rows = bundle[split]
    cal = (
        []
        if repairing
        else (bundle["source_calibration"] if calibration is None else calibration)
    )
    preds, binding = execute(
        code, rows, cal, [] if repairing else cfg["sites"], repairing
    )
    if repairing:
        return {**repair(rows, preds), "bytes": len(code)}
    if cfg["task"] == "bias-in-bios":
        from .bios import selected_neurons

        selected_neurons(binding)
    size = len(code) + (len(encode(binding)) if binding else 0)
    result = agreement(rows, preds)
    return {
        **result,
        "bytes": size,
        "bound_sites": binding,
        "loss": loss(result, size, cfg["weight"], cfg["penalty"]),
    }


def winner(entries):
    valid = [e for e in entries if "validation" in e]
    if not valid:
        raise ValueError("no valid submission")
    return min(valid, key=lambda e: e["objective"])


def snapshot(root, arm, entry):
    raw = (root / "operator" / f"{arm}-{entry['attempt']}.py").read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError("candidate snapshot changed")
    return raw


def submit(root, candidate, arm="search"):
    state, data = load(root)
    if state["closed"] or (arm == "search" and "reuse_budget" in state):
        raise ValueError("search closed")
    if arm not in state or arm not in ("search", "with", "without"):
        raise ValueError("start the reuse stage first")
    entries = state[arm]
    budget = state["budget"] if arm == "search" else state["reuse_budget"]
    if len(entries) >= budget:
        raise ValueError("submission budget exhausted")
    code = candidate.read_bytes()
    trial = {"attempt": len(entries) + 1, "sha256": digest(code)}
    private = root / "operator"
    path = private / f"{arm}-{trial['attempt']}.py"
    with path.open("xb") as f:
        f.write(code)
    entries.append(trial)
    write(private / "state.json", state)
    if len(code) > 8 * 1024**2:
        raise ValueError("8 MiB source limit exceeded")
    val = evaluate(data, code, "validation" if arm == "search" else "repair_validation")
    objective = val["loss"] if arm == "search" else -val["net"]
    if not math.isfinite(objective):
        raise ValueError("nonfinite objective")
    trial.update(validation=val, objective=objective)
    trial["best"] = winner(entries)["attempt"]
    write(private / "state.json", state)
    return trial


def begin_reuse(root, budget):
    state, data = load(root)
    if (
        state["closed"]
        or "reuse_budget" in state
        or "repair_train" not in data
        or budget < 1
    ):
        raise ValueError(
            "need an open run prepared with --reuse and a positive second budget"
        )
    code = snapshot(root, "search", winner(state["search"]))
    for arm in ("without", "with"):
        work = root / arm
        work.mkdir(exist_ok=False)
        write(work / "train.json", data["repair_train"])
        write(
            work / "task.json",
            {
                "budget": budget,
                "task": data["config"]["task"],
                "actions": list(data["repair_train"][0]["actions"]),
            },
        )
        state[arm] = []
    (root / "with" / "frozen.py").write_bytes(code)
    write(
        root / "with" / "bindings.json",
        winner(state["search"])["validation"]["bound_sites"],
    )
    state["reuse_budget"] = budget
    write(root / "operator" / "state.json", state)
    return {"budget_per_arm": budget, "frozen_sha256": digest(code)}


def finish(root):
    state, data = load(root)
    if (root / "report.json").exists():
        return read(root / "report.json")
    search = state["search"]
    best = winner(search)
    if "reuse_budget" in state:
        for arm in ("without", "with"):
            winner(state[arm])
    # Close before touching any test labels. Rerunning finish cannot reopen the budget.
    state["closed"] = True
    write(root / "operator" / "state.json", state)
    report = {
        "protocol": "0.1.0",
        "config": data["config"],
        "seed": state["seed"],
        "budget": state["budget"],
        "bundle_sha256": state["bundle_sha256"],
        "selected": best,
        "curve": [],
    }
    if "checkpoints" in data:
        report["checkpoints"] = data["checkpoints"]
    scores = {}
    leader = None
    for trial in search:
        if "validation" in trial:
            leader = trial["best"]
        if leader and leader not in scores:
            code = snapshot(root, "search", search[leader - 1])
            scores[leader] = evaluate(data, code, "test")
        report["curve"].append(
            {
                "attempt": trial["attempt"],
                "valid": "validation" in trial,
                "best": leader,
                "test": scores.get(leader),
            }
        )
    report["test"] = scores[best["attempt"]]
    if data["config"]["task"] == "bias-in-bios":
        from .bios import debias

        sites = best["validation"]["bound_sites"]
        if report["test"]["bound_sites"] != sites:
            raise ValueError("bindings changed after validation")
        report["debias"] = debias(data, snapshot(root, "search", best), sites)
    if "transfer" in data:
        code = snapshot(root, "search", best)
        report["transfer"] = []
        for n in (0, 1, 4, 16, 32):
            cal = data["target_calibration"][:n]
            try:
                row = evaluate(data, code, "transfer", cal)
            except (ValueError, subprocess.TimeoutExpired):
                row = {"error": "failed at this calibration budget"}
            report["transfer"].append(
                {
                    "pairs": n,
                    "interventions_used": sum(len(c["effects"]) for c in cal),
                    **row,
                }
            )
    if "reuse_budget" in state:
        out = {"budget_per_arm": state["reuse_budget"]}
        for arm in ("without", "with"):
            entry = winner(state[arm])
            out[arm] = {
                "selected": entry,
                "attempts": len(state[arm]),
                "test": evaluate(data, snapshot(root, arm, entry), "repair_test"),
            }
        out["gain"] = out["with"]["test"]["net"] - out["without"]["test"]["net"]
        report["reuse"] = out
    with (root / "curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        keys = ("ordinary", "mistakes", "interventions", "changed")
        writer.writerow(["attempt", "best", "bytes", *keys])
        for point in report["curve"]:
            test = point["test"]
            writer.writerow(
                [
                    point["attempt"],
                    point["best"],
                    test["bytes"] if test else None,
                    *(test[k]["rate"] if test else None for k in keys),
                ]
            )
    write(root / "report.json", report)
    return report
