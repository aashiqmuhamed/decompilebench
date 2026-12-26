"""Run the launcher offline using an isolated stand-in for a coding agent."""

import json
import sys

import pytest

from decompilebench import evaluation as ev


FAKE = r"""
import json
import sys
from pathlib import Path
if "-p" in sys.argv:
    assert sys.argv[sys.argv.index("-p")+1] == Path("prompt.txt").read_text()
work = Path.cwd()
assert not (work / "operator").exists()
assert not (work / "report.json").exists()
assert not (work / "submission.py").exists()
assert "submission.py" in Path("prompt.txt").read_text()
assert "encode" in Path("instructions.md").read_text()
assert json.loads(Path("task.json").read_text())["budget"] == 3
assert len(json.loads(Path("train.json").read_text())) == 1
assert json.loads(Path("calibration.json").read_text()) == []
history = json.loads(Path("feedback.json").read_text())
assert all("test" not in r for r in history)
if not history:
    source = "def predict(x): return 0"
elif len(history) == 1:
    assert history[0]["validation"]["ordinary"]["rate"] == 1
    assert Path("best.py").read_bytes() == Path("previous.py").read_bytes()
    source = "invalid python"
else:
    assert len(history) == 2 and "validation" not in history[-1]
    assert Path("previous.py").read_text() == "invalid python"
    assert "return 0" in Path("best.py").read_text()
    source = "def predict(x): return 1"
Path("submission.py").write_text(source)
"""


def fixture_run(tmp_path):
    row = {"x": [3], "model": 0, "truth": 1, "donors": {}, "tests": []}
    data = {
        "config": {"sites": [], "task": "fixture", "weight": 0, "penalty": 0.0},
        "train": [row],
        "validation": [row],
        "test": [{**row, "model": 1}],
        "source_calibration": [],
    }
    root = tmp_path / "run"
    ev.setup(root, data, 3, 1)
    return root


@pytest.mark.parametrize("claude", [False, True])
def test_loop_stops_before_holdout(tmp_path, claude):
    from examples import run_agent

    root = fixture_run(tmp_path)
    driver = tmp_path / "standin.py"
    driver.write_text(FAKE)
    cmd = [sys.executable, str(driver)]
    if claude:
        # The only executable used by these tests is the current Python interpreter.
        app, *flags = run_agent.claude_command()
        assert app == "claude"
        assert "-p" in flags and "--restricted" in flags
        assert "--no-session-persistence" in flags
        assert flags[flags.index("--tools") + 1] == "Read,Write"
        assert flags[flags.index("-p") + 1] == run_agent.PROMPT
        cmd.extend(flags)
    run_agent.launch(root, cmd)
    run_agent.launch(root, cmd)  # rerunning an exhausted budget makes no calls
    state = json.loads((root / "operator" / "state.json").read_text())
    assert not state["closed"]
    assert not (root / "report.json").exists()
    assert len(state["search"]) == 3 and state["search"][-1]["best"] == 1
    assert ev.finish(root)["selected"]["attempt"] == 1
    with pytest.raises(ValueError, match="closed"):
        run_agent.launch(root, cmd)


def test_missing_submission_does_not_spend_budget(tmp_path):
    from examples import run_agent

    root = fixture_run(tmp_path)
    with pytest.raises(ValueError, match="submission.py"):
        run_agent.launch(root, [sys.executable, "-c", "pass"])
    assert not ev.load(root)[0]["search"]
