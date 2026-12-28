# DecompileBench

**Aashiq Muhamed, Virginia Smith, and Zico Kolter**<br>
Carnegie Mellon University

[Blog post](https://forgelab-research.github.io/blog/neural-network-decompilation/) · [Quick start](#quick-start) · [Run Claude Code](#run-claude-code) · [Bring your own agent](#bring-your-own-agent) · [Tasks](docs/tasks.md) · [Citation](#citation)

**DecompileBench is a benchmark for automated mechanistic interpretability.** Across six tasks, an AI agent studies a model’s behavior and writes a standalone Python program that predicts the model’s answers.

The agent revises its program using validation feedback, up to a fixed number of submissions. The evaluator selects the program with the lowest validation loss and tests it on new inputs. Five tasks also test whether the program predicts how the model’s answers change when we intervene on its components.

<picture>
  <source media="(max-width: 640px)" srcset="docs/figures/autoresearch-loop-mobile.png">
  <img src="docs/figures/autoresearch-loop.png" width="100%" alt="The autoresearch loop. An agent runs experiments, submits a program and uses validation feedback to revise it. The evaluator freezes the selected program and tests it on held-out inputs before and after interventions.">
</picture>

## Quick start

Use Python 3.10 or newer. Start in a fresh environment.

```bash
git clone https://github.com/aashiqmuhamed/decompilebench.git
cd decompilebench
python3 -m venv .venv
source .venv/bin/activate
```

Choose the GPU or CPU example below. The `prepare` command creates the training, validation and test splits and records the model’s answers on your machine. Both examples allow three validation submissions.

| Step | NVIDIA GPU | CPU |
| --- | --- | --- |
| Install | `python -m pip install '.[lm]'` | `python -m pip install '.[cpu]'` |
| Verify | `python -c "import torch; print(torch.cuda.get_device_name(0))"` | `decompilebench smoke` |
| Prepare | `decompilebench prepare qwen-max runs/demo --device cuda --quick --budget 3` | `decompilebench prepare induction runs/demo --quick --budget 3` |

The GPU example uses Qwen2.5-Coder-1.5B-Instruct to predict the output of a Python function. It requires CUDA-enabled PyTorch. The CPU example trains a small transformer on a sequence prediction task. It requires no model downloads or API keys.

Next, run [Claude Code](#run-claude-code) or [your own agent](#bring-your-own-agent). After `finish`, read `runs/demo/report.json` for the scores and `runs/demo/curve.csv` for progress by submission. For a full run, omit `--quick` and choose a new directory.

## Run Claude Code

With [Claude Code](https://code.claude.com/docs/en/headless) installed and signed in, run the following from the repository root after preparation.

```bash
python examples/run_agent.py runs/demo --claude-code --review
decompilebench finish runs/demo
```

The [launcher](examples/run_agent.py) starts a fresh Claude Code process for each attempt. Its prompt is defined at the top of the file. Claude reads the training examples and writes `submission.py`. After validation, the launcher passes the score history, previous attempt and best program to the next iteration. Only `finish` evaluates held-out data.

**Cost and access.** Each launch uses your Claude account and can send the supplied examples, program and feedback to Claude. The launcher sets a [CLI spending limit](https://code.claude.com/docs/en/cli-reference) of $2 per invocation based on estimated API cost. The benchmark budget counts submitted files. A failed launch can incur costs even if no file is submitted.

**Review generated code.** With `--review` you see each file before it executes. If you decline, the loop stops. Rerunning the launcher continues from the recorded attempts. The evaluator runs Python locally without a sandbox. Use an isolated environment for untrusted submissions.

## Bring your own agent

Replace Claude Code with any command that reads the working directory and writes one `submission.py` file. Use an absolute path to your script. Place `--command` last.

```bash
python examples/run_agent.py runs/demo --review --command python /absolute/path/to/my_agent.py
decompilebench finish runs/demo
```

Each call starts in a fresh directory. Read `prompt.txt` and `instructions.md` for the assignment, `task.json`, `train.json` and `calibration.json` for observations, and `feedback.json` for previous validation results. The launcher supplies `previous.py` and `best.py` when available. A submitted file that fails evaluation still consumes one attempt. The launcher never calls `finish` for you.

<details>
<summary>Use the evaluator directly from your existing agent loop</summary>

```bash
decompilebench prepare induction runs/one --quick --budget 3
```

Give the agent only the contents of `runs/one/agent/` and the [agent instructions](docs/agent.md). Ask it to return one self-contained Python file named `submission.py`. Any agent that can write a file can participate. Keep the run directory on the operator side.

```bash
# Check training predictions without spending an attempt.
decompilebench check runs/one submission.py

# Send the validation feedback to the agent. Repeat with each revision.
decompilebench submit runs/one submission.py

# Close the search and evaluate the best validation submission so far at each step.
decompilebench finish runs/one
```

Read `runs/one/report.json` for the selected submission and exact counts. Plot the columns of `runs/one/curve.csv` against `attempt` to compare search strategies. Held-out results are computed only after the search closes. Remove `--quick` and use a new directory for a full run.

See the [protocol and trust model](docs/protocol.md) for how to keep held-out data separate.

</details>

## What can I measure?

| Evaluation | Run | Primary result |
| --- | --- | --- |
| [Predict behavior](docs/protocol.md#scores) | All six tasks | Exact agreement on new inputs and on model mistakes |
| [Predict interventions](docs/protocol.md#scores) | All tasks except `qwen-max` | Agreement after swaps or ablations, including changes to the model’s answer |
| [Debias a classifier](docs/tasks.md#bias-in-bios) | `bias-in-bios` | Change in accuracy for each group after a single global intervention |
| [Transfer a program](docs/protocol.md#transfer) | `lookup` or `pythia-lookup` | Agreement on a second model at each calibration budget |
| [Reuse an explanation](docs/protocol.md#reuse) | `induction --reuse` or `gemma-add --reuse` | Additional net corrections with access to the frozen program |

## Comparing agents

Prepare the task once and copy the run directory before either agent submits a program. This gives both agents the same model, data splits and submission budget. Give each agent access only to its own training materials and validation feedback.

By default, `prepare` draws a private seed for the data splits. To reproduce a run, pass the seed from `report.json` to `prepare` with `--seed`. See [reproducibility](docs/protocol.md#reproducibility) for a worked example.

## Guides

- [Tasks and model setup](docs/tasks.md) — split sizes, model requirements and commands for all six tasks
- [Agent instructions](docs/agent.md) — how to submit a program and bind its variables to model components
- [Evaluation protocol](docs/protocol.md) — validation loss, test metrics and reporting guidelines

Already have predictions? Install with `python -m pip install .` and use [the scoring functions](decompilebench/metrics.py) without PyTorch. For development, install `'.[cpu,lm,bios,test]'` and run `python -m pytest -q`.

## Citation

Aashiq Muhamed, Virginia Smith, and Zico Kolter. [*Towards Scalable Neural Network Decompilation*](https://forgelab-research.github.io/blog/neural-network-decompilation/). Forge Lab, Carnegie Mellon University, 2026.

```bibtex
@misc{muhamed2026decompilation,
  title  = {{Towards Scalable Neural Network Decompilation}},
  author = {Muhamed, Aashiq and Smith, Virginia and Kolter, Zico},
  year   = {2026},
  note   = {Forge Lab blog, Carnegie Mellon University},
  url    = {https://forgelab-research.github.io/blog/neural-network-decompilation/}
}
```
