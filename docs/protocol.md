# Evaluation protocol

## Operator workflow

Prepare a new directory for each run. `prepare` creates the splits and records the model’s answers. It writes training observations under `agent/`, including an activation matrix for Bias in Bios. Keep `operator/`, the split seed, future tasks and other agents’ work private. Use a fresh agent context per run.

Agents can inspect the supplied training observations without limit. Report any additional access to weights, activations or probes separately.

`check` scores the training set locally. `submit` snapshots the candidate and returns aggregate validation feedback. A submission counts as soon as its bytes have been saved, even if execution fails. The first submission attaining the lowest validation loss wins ties. Failed attempts leave the current best unchanged. Run one command at a time per directory.

`finish` closes the budget, even if submissions remain. The operator evaluates each validation winner on the test data, then produces the curve and final report. No test label or test score is returned during search. Repeating `finish` reads the saved report. Keep the report away from agents assigned future runs on these inputs.

## Reproducibility

For a matched comparison, prepare one run and copy it before the first submission. Use the same access conditions and submission limit for both agents. Each agent receives only the contents of its own `agent/` directory and its own validation feedback.

```bash
decompilebench prepare induction runs/agent-a --budget 12
cp -R runs/agent-a runs/agent-b
```

By default, `prepare` draws a fresh private seed for sampling inputs and interventions. The operator can find it in `operator/state.json` during the run and in `report.json` after `finish`. To repeat the data selection, use the same task, options and seed in a new directory. For example, if the recorded seed was 42, run

```bash
decompilebench prepare induction runs/replay --budget 12 --seed 42
```

Model training uses separate seeds. Induction and lookup use 1 for the first transformer and lookup uses 2 for the second. Optional Pythia finetuning uses 1 and 2. The Bias in Bios classifier uses 42. The split seed does not control the agent’s own sampling.

Retain the prepared run directory to preserve the exact model responses. When recreating a run, match the model revisions, software versions and device. For comparisons across multiple seeds, prepare a fresh run for each seed and repeat the paired evaluation.

## Scores

Let `M` be the model, `P` the program and `y` the correct answer. An intervention gives answers `M′` and `P′`. Report four exact-match rates, each with its denominator.

| Field | Comparison | Included examples |
| --- | --- | --- |
| `ordinary` | P = M | All ordinary inputs |
| `mistakes` | P = M | M ≠ y |
| `interventions` | P′ = M′ | All intervention tests |
| `changed` | P′ = M′ | M′ ≠ M |

`model_accuracy` is the rate at which M = y. On mistakes, predicting a different wrong answer gets no credit. If a subset is empty, the report records `null`. A program that always repeats the model’s original answer scores zero on changed answers.

For ordinary agreement A, intervention agreement B, intervention weight w and length penalty λ, minimize

```text
(1 − w) × (1 − A) + w × (1 − B) + λ × bytes / 1024
```

The evaluator counts the source file including embedded parameters and the compact JSON bytes of the ordered binding list if nonempty. The behavioral track omits the intervention term. The two subset scores are diagnostics. All tasks use the same Python submission format. Historical experiments used several program representations and scoring conventions.

| Task | w | λ per KiB |
| --- | ---: | ---: |
| Induction | 1/2 | 0.001 |
| Lookup and Pythia lookup | 1/2 | 0.0001 |
| Gemma addition and Bias in Bios | 2/3 | 0.0001 |
| Qwen maximum | 0 | 0.0001 |

To score existing predictions directly, pass one list of answers per example. Put the ordinary prediction first, followed by the interventions in row order.

```python
from decompilebench.metrics import agreement

rows = [{"truth": 2, "model": 1, "tests": [{"model": 3}, {"model": 1}]}]
scores = agreement(rows, [[1, 1, 1]])
assert scores["mistakes"]["rate"] == 1
assert scores["interventions"]["rate"] == 0.5
assert scores["changed"]["rate"] == 0
```

## Debiasing

On [Bias in Bios](tasks.md#bias-in-bios), validation uses ordinary predictions, head and feed-forward interventions, and the size penalty. The operator freezes the winning program and its ordered bindings before testing the proposed neuron edit. The agent receives no feedback about how the edit affects the balanced test set.

The `test` field reports prediction agreement as usual. The separate `debias` field scores the single global edit specified by the selected program’s `L0N` bindings.

| Field | Interpretation |
| --- | --- |
| `neurons` | Indices zeroed in the first feed-forward layer before the down projection. An empty list leaves the classifier unchanged. |
| `before`, `after` | Classifier accuracy against the occupation labels on the same balanced test examples |
| `groups`, `worst_group` | Accuracy by occupation and gender, and the lowest group accuracy before and after editing |
| `corrected`, `introduced`, `net` | Errors fixed, new errors and their difference |
| `program_agreement`, `changed` | Agreement with the edited classifier overall and on examples where its answer changed |

Report all four group results alongside the overall change. A gain in average accuracy can conceal a drop for one group.

## Transfer

Freeze the selected source file. Rerun its binding procedure on nested prefixes of 32 fresh pairs from the second model. Each pair supplies one measurement per head. We count all measurements supplied to the procedure. For four heads the budgets are 0, 4, 16, 64 and 128 interventions. For 48 heads they are 0, 48, 192, 768 and 1,536. Group interventions on the evaluation lists are scored separately.

For a chosen agreement threshold, report the smallest tested budget meeting it, or “unreached”. A failed calibration is recorded as a failure. No target score is used to choose the source program.

## Reuse

Reserve the second task at preparation time. Do not send this section to the first agent. Use an independent agent for each repair arm.

```bash
decompilebench prepare induction runs/pair --reuse --budget 12
# Run the initial search. Submit one or more programs before opening the arms.
decompilebench submit runs/pair submission.py
decompilebench reuse runs/pair --budget 6
# Give each repair agent only its own folder. Collect a single file from each.
decompilebench submit runs/pair control.py --arm without
decompilebench submit runs/pair assisted.py --arm with
# Repeat within the same submission limit for each arm.
decompilebench finish runs/pair
```

Give both repair agents the following instruction.

> Write one self-contained Python file defining `choose(x, truth)`. The function receives the input and correct answer. Return one action string from `task.json`, including `none` for no intervention. Each training row contains the target’s answer under every available action. Maximize errors corrected minus new errors introduced. If you received an explanation, you can study it and inline useful code or fitted parameters in your submission. Use no external files or model calls at evaluation time.

The two workspaces contain identical training measurements and budgets. Only `with/` receives `frozen.py` and its selected `bindings.json`. Neither repair policy receives held-out responses. Select each policy by maximum validation net corrections, breaking ties by earliest submission. Score the policies on the same fresh test examples. The reported gain is the assisted policy’s net corrections minus the control’s. A wrong answer changed to a different wrong answer counts as zero.

## Reporting

Report the task, software versions, model identities, preparation profile, split sizes, access conditions, number of attempted submissions, size and all applicable scores. Report training cost, model calls and time separately. An equal submission limit does not guarantee equal compute. Compare multiple independent runs and retain failures. For generalization claims, reserve entire tasks or model families before developing the agent. This repository supplies a local protocol, without a hosted hidden test set or leaderboard.

## Trust model

Use this harness only for trusted local code. The subprocess and separate folders reduce accidental leakage. They are not a security boundary. Someone with access to the operator filesystem can inspect the hidden examples or change the score. For untrusted agents, use a separate isolated evaluation service. Do not put credentials, the operator directory or network access in a candidate’s environment. Do not upload entire run directories. A report may include local checkpoint paths, so check it before sharing.
