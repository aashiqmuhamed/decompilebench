import copy
import random

import pytest

from decompilebench import evaluation as ev
from decompilebench.data import language_inputs
from decompilebench.metrics import agreement, loss, repair
from decompilebench.worker import invoke


def test_agreement_is_distinct_from_accuracy():
    rows = [
        dict(truth=2, model=1, tests=[{"model": 3}, {"model": 1}]),
        dict(truth=2, model=2, tests=[]),
    ]
    result = agreement(rows, [[1, 1, 1], [2]])
    assert result["model_accuracy"]["rate"] == 0.5
    assert result["mistakes"]["rate"] == 1
    assert result["interventions"]["rate"] == 0.5
    assert result["changed"] == dict(matched=0, total=1, rate=0)
    assert loss(result, 2048, 0.5, 0.001) == pytest.approx(0.252)
    with pytest.raises(ValueError):
        agreement(rows, [[1], [2]])
    with pytest.raises(ValueError):
        agreement(rows, [[1, 1, 1]])
    assert agreement(rows[1:], [[2]])["mistakes"]["rate"] is None


def test_edit_counts_include_harm():
    rows = [
        {"truth": 0, "model": y, "actions": {"edit": z}}
        for y, z in [(1, 0), (0, 1), (2, 2)]
    ]
    assert repair(rows, ["edit"] * 3) == dict(
        corrected=1, introduced=1, net=0, edits=3, total=3
    )
    with pytest.raises(ValueError):
        repair(rows, ["missing"] * 3)


def test_worker_runs_separate_donors_and_keeps_original_input():
    request = dict(
        sites=["a", "b", "c"],
        calibration=[],
        repair=False,
        examples=[
            dict(
                x=[1, 2],
                donors={"d": [3, 4], "e": [5, 6]},
                patches=[{"a": "d", "b": "e"}, {"c": "d"}, {"a": None}],
            )
        ],
    )
    m = {
        "bind": lambda cal: ["a", "b"],
        "encode": lambda x, s: dict(zip(s, x)),
        "decode": lambda x, v: 100 * x[0] + 10 * v["a"] + v["b"],
    }
    assert invoke(m, request)["answers"] == [[112, 136, 112, 102]]
    m["bind"] = lambda cal: ["bad"]
    with pytest.raises(ValueError):
        invoke(m, request)


def test_no_cross_split_renamings_or_reversals():
    for task in ["gemma-add", "qwen-max"]:
        seen = set()
        rng = random.Random(4)
        groups = set()
        for _ in range(3):
            for r in language_inputs(rng, task, 100, seen):
                for x in [r["x"], *r["donors"].values()]:
                    key = (
                        tuple(sorted(x))
                        if task == "gemma-add"
                        else tuple(sorted(set(x)).index(v) for v in x)
                    )
                    assert key not in groups
                    groups.add(key)


def run_dir(tmp_path):
    row = {"x": [3], "truth": 3, "model": 1, "tests": [], "donors": {}}
    bundle = {
        "config": {"sites": [], "task": "fixture", "weight": 0, "penalty": 0.001},
        "train": [row],
        "test": [{**row, "model": 2}],
        "validation": [row],
        "source_calibration": [],
    }
    for split in ("train", "validation", "test"):
        bundle["repair_" + split] = [{**row, "actions": {"none": 1, "edit": 3}}]
    root = tmp_path / "r"
    ev.setup(root, bundle, 3, 32)
    return root, tmp_path / "c.py"


def test_validation_budget_snapshot_and_no_test_selection(tmp_path):
    r, p = run_dir(tmp_path)
    p.write_text("def predict(x): return 1")
    first = ev.submit(r, p)
    assert "test" not in first and not (r / "report.json").exists()
    p.write_text("bad syntax")
    with pytest.raises(ValueError):
        ev.submit(r, p)
    p.write_text("def predict(x): return 2")
    assert ev.submit(r, p)["best"] == 1
    with pytest.raises(ValueError, match="budget"):
        ev.submit(r, p)
    report = ev.finish(r)
    assert report["test"]["ordinary"]["rate"] == 0
    assert [v["best"] for v in report["curve"]] == [1, 1, 1]
    assert ev.finish(r) == report
    with pytest.raises(ValueError, match="closed"):
        ev.submit(r, p)


def test_paired_reuse_is_frozen(tmp_path):
    r, p = run_dir(tmp_path)
    p.write_text("def predict(x): return 1")
    ev.submit(r, p)
    ev.begin_reuse(r, 1)
    assert (r / "with" / "frozen.py").read_bytes() == p.read_bytes()
    assert not (r / "without" / "frozen.py").exists()
    assert (r / "with" / "train.json").read_bytes() == (
        r / "without" / "train.json"
    ).read_bytes()
    with pytest.raises(ValueError):
        ev.submit(r, p)
    with pytest.raises(ValueError):
        ev.finish(r)
    for arm, action in [("with", "edit"), ("without", "none")]:
        p.write_text(f"def choose(x,truth):return {action!r}")
        from decompilebench.cli import run
        from argparse import Namespace

        check = run(Namespace(cmd="check", run=r, file=p, arm=arm))
        assert check["total"] == 1
        ev.submit(r, p, arm)
    assert ev.finish(r)["reuse"]["gain"] == 1


def test_transfer_runs_only_after_selection(tmp_path):
    r, p = run_dir(tmp_path)
    _, d = ev.load(r)
    d["transfer"] = copy.deepcopy(d["test"])
    d["target_calibration"] = [{"effects": {"head": 2}}] * 32
    t = tmp_path / "target"
    ev.setup(t, d, 1, 1)
    p.write_text("def predict(x): return 1")
    assert "transfer" not in ev.submit(t, p)
    assert [s["interventions_used"] for s in ev.finish(t)["transfer"]] == [
        0,
        1,
        4,
        16,
        32,
    ]
