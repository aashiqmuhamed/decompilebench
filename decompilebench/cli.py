"""Operator interface. Agents only need the contents of their assigned folder."""

import argparse
import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

from . import data
from . import evaluation as ev


def args():
    p = argparse.ArgumentParser(prog="decompilebench", description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    prepare = commands.add_parser(
        "prepare", help="generate splits and evaluate the target"
    )
    prepare.add_argument("task", choices=(*data.TASKS, "pythia-lookup"))
    prepare.add_argument("run", type=Path)
    prepare.add_argument("--budget", type=int, default=12)
    prepare.add_argument(
        "--seed", type=int, help="private split seed (default: fresh random seed)"
    )
    prepare.add_argument(
        "--quick", action="store_true", help="smoke profile with fewer inputs"
    )
    prepare.add_argument(
        "--reuse",
        action="store_true",
        help="reserve a separate intervention-choice task",
    )
    prepare.add_argument(
        "--device",
        default="cpu",
        help="device for Gemma, Qwen and Pythia tasks, including bias-in-bios",
    )
    prepare.add_argument("--source", help="source Pythia checkpoint")
    prepare.add_argument("--target", help="transfer Pythia checkpoint")
    prepare.add_argument(
        "--finetune-steps",
        type=int,
        default=0,
        help="Pythia only; zero uses already finetuned weights",
    )
    for name, help_text in [
        ("check", "evaluate on training examples only"),
        ("submit", "consume a validation attempt"),
        ("reuse", "freeze search and open two paired repair arms"),
        ("finish", "close submissions permanently and score selected snapshots"),
        ("smoke", "test the evaluator with an inert constant prediction"),
    ]:
        c = commands.add_parser(name, help=help_text)
        if name != "smoke":
            c.add_argument("run", type=Path)
        if name in ("submit", "check"):
            c.add_argument("file", type=Path)
            c.add_argument(
                "--arm", choices=("search", "with", "without"), default="search"
            )
        if name == "reuse":
            c.add_argument("--budget", type=int, default=12)
    return p.parse_args()


def run(a):
    if a.cmd == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            ev.setup(root, data.prepare("induction", 123, True), 1, 123)
            file = root / "agent" / "check.py"
            file.write_text("def predict(x): return 0\n")
            ev.submit(root, file)
            return ev.finish(root)["test"]
    root = a.run
    if a.cmd == "prepare":
        if root.exists() or a.budget <= 0:
            raise ValueError("choose a new run directory and a positive budget")
        seed = a.seed if a.seed is not None else secrets.randbits(63)
        if a.task == "pythia-lookup":
            if a.reuse:
                raise ValueError("reuse requires induction or gemma-add")
            from .pythia import prepare_pair

            bundle = prepare_pair(
                a.source, a.target, seed, a.quick, a.device, a.finetune_steps
            )
        else:
            if a.source or a.target or a.finetune_steps:
                raise ValueError("checkpoint options require pythia-lookup")
            bundle = data.prepare(a.task, seed, a.quick, a.reuse, a.device)
        config = ev.setup(root, bundle, a.budget, seed)
        return {
            "workspace": str(root / "agent"),
            "budget": a.budget,
            "profile": config["profile"],
            "training_examples": len(bundle["train"]),
        }
    if a.cmd == "check":
        work = root / ("agent" if a.arm == "search" else a.arm)
        split = "train" if a.arm == "search" else "repair_train"
        d = {"config": ev.read(work / "task.json"), split: ev.read(work / "train.json")}
        if a.arm == "search":
            d["source_calibration"] = ev.read(work / "calibration.json")
        return ev.evaluate(d, a.file.read_bytes(), split)
    if a.cmd == "submit":
        return ev.submit(root, a.file, a.arm)
    if a.cmd == "reuse":
        return ev.begin_reuse(root, a.budget)
    result = ev.finish(root)
    return {
        "report": str(root / "report.json"),
        "selected_attempt": result["selected"]["attempt"],
        "test": result["test"],
        **{k: result[k] for k in ("transfer", "reuse", "debias") if k in result},
    }


def main():
    try:
        print(json.dumps(run(args()), indent=2))
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.TimeoutExpired,
        ImportError,
    ) as exc:
        print(f"decompilebench: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
