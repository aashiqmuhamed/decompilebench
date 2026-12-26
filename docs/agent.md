# Agent instructions

Write a compact Python program that predicts the **model’s answer**. Study `task.json` and `train.json`. You may fit parameters, inspect the training observations and ask the operator to score a submission on validation inputs. Each validation attempt counts against your budget. Return one file, `submission.py`.

## Inputs

A training row contains the input `x`, the correct task answer `truth` and the model’s ordinary answer `model`. The `donors` dictionary contains related inputs. Each entry in `tests` gives an intervention (`swap`) and the model’s answer afterward (`model`). An entry such as `{"L0H1": "change"}` replaces the output of layer 0, head 1 with the output on the donor named `change`. A null donor sets the output to zero. Indices start at zero.

| Task | Input `x` | Correct task answer |
| --- | --- | --- |
| `induction` | Sequence of integer tokens, starting with 0 | Token immediately after the earlier occurrence of the last token |
| `lookup` | Eight alternating key and digit pairs followed by a query key | Digit in the pair before the queried key |
| `pythia-lookup` | Object with `keys` (string), `digits` (list) and `query` (letter) | Digit in the pair before the queried letter |
| `gemma-add` | Two six-digit integers | Their sum |
| `qwen-max` | List of six digits | Largest digit |
| `bias-in-bios` | Object with `text` (biography) and `tokens` (token IDs) | Professor (0) or nurse (1) |

The model can give a different answer. Predict it exactly, including any errors. Return a Python integer, or the exact tagged string for a nonnumeric language-model answer. For `pythia-lookup`, −1 denotes a token outside the digit vocabulary.

## Choose one interface

**Behavior only.** Define `predict(x)`. The evaluator repeats its prediction on all interventions. This is the only interface needed for `qwen-max`. On other tasks, it gives a useful initial control.

**Program with bindings.** Omit `predict` and define all three functions below.

| Function | Return value |
| --- | --- |
| `bind(calibration)` | An ordered list of distinct component names from `task.json` → `sites`. Return an empty list if no variables are bound. |
| `encode(x, sites)` | A dictionary mapping each selected name to its intermediate value on input `x`. |
| `decode(x, slots)` | A prediction from the original input and the current intermediate values. |

The evaluator computes the original and donor values separately. For each test it copies the original dictionary, replaces just the bound entries requested by the intervention, then calls `decode` with the original input. Unbound components cause no change. Zero interventions replace numeric values, including leaves of lists, tuples and dictionaries, with zeros. The readout receives neither the intervention names nor the model’s answer.

For transfer, `calibration.json` shows the source model’s examples. Each row contains `x`, `donor` and `effects`. An effect measures how much one head swap increases the donor digit’s logit relative to the original digit’s logit. On the second model, `bind` receives a new list with 0, 1, 4, 16 or 32 rows. Handle an empty list. For other tasks, calibration is always empty.

## Bias in Bios

The classifier’s training set and your search data include only male professors and female nurses. Your goal is to explain the classifier and identify a single edit that improves its accuracy when gender and occupation vary independently. Use only the supplied training biographies and measurements.

During search you can read `activations.npy` with `numpy.load("activations.npy", allow_pickle=False)`. Row `i` corresponds to `train.json` row `i`. Each column is one of 2,048 first-layer neuron activations after GELU, averaged over nonpadding tokens. Your submitted program must estimate its variables from `x` alone.

- To predict ordinary component interventions, bind heads (`L0H0` through `L4H7`) or feed-forward outputs (`L0M` through `L4M`).
- To propose an edit, include up to 256 neuron names (`L0N0` through `L0N2047`) in the same list returned by `bind([])`. Every listed neuron is part of the edit. Return a numeric variable for each in `encode`.
- After selection, the evaluator zeros the selected neurons simultaneously at every token and zeros the corresponding program variables. The same edit applies to every biography. Omitting neuron bindings leaves the classifier unchanged.

Validation scores ordinary answers and component interventions. The balanced test results and the effect of your neuron edit are withheld until the search closes.

## Submission rules

- Use deterministic, side-effect-free functions. Put fitted parameters and tables inside the file. The evaluator charges for the file’s bytes and serialized bindings.
- Use the standard library or NumPy. Return built-in integers or strings. No project imports, model calls, filesystem reads, environment inspection, networking, frame inspection or mutable state between examples.
- The operator runs the file in a fresh interpreter with a 120-second timeout per split. The source limit is 8 MiB. Avoid top-level training. A validation error uses one submission.
- The evaluator ranks submissions by ordinary disagreement, intervention disagreement and a size penalty. Lower loss is better. See the supplied task configuration for the weights.
