"""Drive an existing DecompileBench search with a file-based agent command."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from decompilebench import evaluation as ev

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "agent.md"
PROMPT = """Write one standalone Python submission for DecompileBench.
Read instructions.md and task.json. Study examples from train.json (one
record per line inside the array). Read calibration.json if applicable.
Read feedback.json for validation results on previous submissions. If present,
best.py has the lowest validation loss so far and previous.py is the latest
attempt. Improve on them using the training evidence. A missing validation
result means that attempt failed. Follow the submission rules exactly.
Write the complete candidate to submission.py in this directory. Do not
run it, change other files, or request held-out data. The evaluator scores it.
"""


def claude_command():
    return [
        "claude",
        "-p",
        PROMPT,
        "--restricted",
        "--strict-mcp-config",
        "--tools",
        "Read,Write",
        "--allowedTools",
        "Read,Write",
        "--no-session-persistence",
        "--max-budget-usd",
        "2",
    ]


def stage(folder, root, state, data):
    (folder / "instructions.md").write_bytes(GUIDE.read_bytes())
    (folder / "prompt.txt").write_text(PROMPT)
    config = {**data["config"], "budget": state["budget"], "protocol": "0.1.0"}
    for name, value in [
        ("task", config),
        ("calibration", data["source_calibration"]),
        ("feedback", state["search"]),
    ]:
        (folder / (name + ".json")).write_text(json.dumps(value, indent=2))
    lines = (json.dumps(row) for row in data["train"])
    (folder / "train.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")
    if "activations_sha256" in config:
        path = root / "agent" / "activations.npy"
        if ev.digest(path.read_bytes()) != config["activations_sha256"]:
            raise ValueError("training activations changed")
        shutil.copyfile(path, folder / "activations.npy")
    history = state["search"]
    if history:
        (folder / "previous.py").write_bytes(ev.snapshot(root, "search", history[-1]))
        if any("validation" in trial for trial in history):
            (folder / "best.py").write_bytes(
                ev.snapshot(root, "search", ev.winner(history))
            )


def launch(root, command, review=False):
    """Run one command per remaining validation attempt. Never run the final test."""
    while True:
        state, data = ev.load(root)
        if state["closed"] or "reuse_budget" in state:
            raise ValueError("search closed")
        attempt = len(state["search"]) + 1
        if attempt > state["budget"]:
            print("Submission limit reached. Use decompilebench finish or reuse.")
            return
        print(f"Attempt {attempt} of {state['budget']}", flush=True)
        with tempfile.TemporaryDirectory(prefix="decompilebench-agent-") as tmp:
            work = Path(tmp)
            stage(work, root, state, data)
            subprocess.run(command, cwd=work, check=True, stdin=subprocess.DEVNULL)
            candidate = work / "submission.py"
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError("command must write a regular submission.py file")
            if review:
                print(candidate.read_text())
                if input("Run this candidate? [y/N] ").strip().lower() != "y":
                    print("Stopped before submission.")
                    return
            try:
                trial = ev.submit(root, candidate)
            except (ValueError, subprocess.TimeoutExpired) as exc:
                # Only retry if the evaluator actually charged this attempt.
                if len(ev.load(root)[0]["search"]) != attempt:
                    raise
                print(f"Invalid attempt {attempt}: {exc}", file=sys.stderr)
            else:
                print(json.dumps(trial, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="directory created by decompilebench prepare"
    )
    parser.add_argument(
        "--review", action="store_true", help="inspect each file before executing it"
    )
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument(
        "--claude-code", action="store_true", help="call the signed-in Claude Code CLI"
    )
    choices.add_argument(
        "--command", nargs=argparse.REMAINDER, help="agent command and arguments, last"
    )
    args = parser.parse_args()
    command = claude_command() if args.claude_code else args.command
    if not command:
        parser.error("supply an executable after --command")
    try:
        launch(args.run, command, args.review)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Agent stopped: {exc}\n")


if __name__ == "__main__":
    main()
