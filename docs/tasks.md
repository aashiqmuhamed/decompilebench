# Tasks

The table lists the number of original inputs in each split for a full run. Donor inputs stay in the same split as their corresponding originals. To repeat a run or compare agents on the same examples, see [reproducibility](protocol.md#reproducibility).

| Task | Train | Validation | Test | Model |
| --- | ---: | ---: | ---: | --- |
| [`induction`](#induction) | 32 | 128 | 512 | Local two-layer transformer |
| [`lookup`](#lookup-and-transfer) | 96 | 32 | 512 per model | Two local transformers |
| [`gemma-add`](#language-models) | 5,099 | 1,000 | 1,000 | Gemma 2 2B Instruct |
| [`qwen-max`](#language-models) | 512 | 512 | 1,024 | Qwen2.5-Coder-1.5B-Instruct |
| [`pythia-lookup`](#pythia-transfer) | 96 | 32 | 512 per model | Two Pythia-70M checkpoints |
| [`bias-in-bios`](#bias-in-bios) | 4,096 | 1,000 | 1,736 | Frozen Pythia-70M-deduped with a linear occupation classifier |

Use `--quick` to check the pipeline on fewer inputs. The model architecture and download requirements stay the same. The task configuration records the actual split sizes.

Induction and lookup train locally on CPU. The other four tasks support `--device cuda` on an NVIDIA GPU with CUDA-enabled PyTorch. The default is `--device cpu`.

## Induction

The last token occurs once earlier in the input. Predict the token that followed it. For example, the target for `A B C A` is `B`. We train a causal transformer for 450 steps. It has two layers with two attention heads each. Inputs have 12, 16 or 20 tokens including the start token. We exclude evaluation sequences and their donors from model training.

We intervene on a head’s output at all positions before the output projection. For each head we use an identical donor, a changed continuation, a changed matching token, a changed distractor and a zero intervention. For each pair of heads we also test changing both continuations and zeroing both outputs. The final split adds one mixed-donor intervention per pair. This gives 32 interventions per training or validation input and 38 per test input.

With `--reuse`, new inputs are reserved for choosing repairs. The possible actions are no change or scaling one head by 0, 0.5 or 1.5. Full runs use 256 repair training inputs, 64 validation inputs and 256 test inputs.

## Lookup and transfer

`lookup` tests the same code on two independently trained CPU models. A binding tells the evaluator which attention head corresponds to each program variable. The agent’s binding procedure can update those associations on the second model. The evaluator charges for individual interventions used to calibrate the bindings.

```bash
decompilebench prepare lookup runs/transfer --budget 12
# Run the agent, then use finish to generate the transfer curve.
```

Eight key–digit pairs are followed by a query key. Return the digit in the preceding pair. In `F 7 T 3`, querying `T` gives `7`. The donor changes only that digit. The model runs on the original list. Selected heads receive their donor outputs at the final query token.

Each transformer trains for 1,800 steps. Keys are tokens 10–31. Digits can repeat. The evaluator tests all subsets of one, two or three heads. The 32 calibration inputs for the second model are disjoint from both test splits. The source binding procedure sees measurements from the first 32 training inputs.

## Language models

```bash
python -m pip install '.[lm]'
decompilebench prepare qwen-max runs/python --device cuda --quick
decompilebench prepare gemma-add runs/add --device cuda --quick
```

The optional adapters use Hugging Face Transformers. Obtain access to the Gemma checkpoint and authenticate on the operator machine before preparation. Only the operator needs the model. The package pins the Gemma and Qwen revisions in [lm.py](../decompilebench/lm.py). It uses greedy decoding up to 32 tokens, in BF16 on supported CUDA devices and FP32 otherwise. We parse a standalone integer, allowing thousands separators and terminal punctuation. Other or truncated outputs are tagged and scored by exact string match.

**Gemma addition.** The user asks for a sum without commas. We supply the assistant prefix `a + b = ` with both operands filled in and compare the entire generated answer. A pair and its reversal belong to the same group. We sample without replacement across all original and donor groups. For each original, select two distinct components uniformly from the attention heads and feed-forward layers. Zero one and substitute a donor output for the other in separate trials. We overwrite just the prompt positions at each decoding step. A head is measured before its output projection, a feed-forward layer at its output.

With `--reuse`, a separate repair set has 768 training, 256 validation and 4,096 test sums. Each action scales one of neurons 5109, 3862 and 6850 in layer 16 by 0.25, 0.5, 1.5 or 1.75. The operator intervenes on the input to the feed-forward down projection at the first five prediction positions. We also record the unedited answer. The repair policy gets the correct sum. Gemma’s prompt contains only the problem and the answer prefix.

**Qwen maximum.** We show Qwen a Python function, its description and a list of six digits. The function returns the largest digit. We group inputs by relative order and equality, so order-preserving renamings cannot cross splits. This track evaluates ordinary answers only. The Python function is the input given to the model.

## Pythia transfer

Provide two distinct Hugging Face directories or model IDs with compatible tokenizers and safetensors weights. By default the adapter expects two Pythia-70M models already finetuned on the lookup rule.

```bash
decompilebench prepare pythia-lookup runs/pythia --device cuda \
  --source /path/to/first-lookup-model --target /path/to/second-lookup-model
```

Alternatively, start from two different pretrained checkpoints and set `--finetune-steps N` to train each for N steps on newly generated lookup lists. For example, use `--source EleutherAI/pythia-70m --target EleutherAI/pythia-70m-deduped --finetune-steps 1000`. This is a training recipe for a new experiment. Inspect both models’ task accuracy in the report before interpreting transfer.

The prompt begins with ` Map :`, then eight space-separated letter–digit pairs and the query letter. The answer is the next token. We use distinct keys and digits, query indices 2–5 (zero based), and a replacement digit absent from the original list. Key sequences stay disjoint across splits. For each test input we draw four random subsets at each of 12, 24 and 36 of the 48 heads. The calibration panels probe heads individually. A single swap changes a head’s output at the query token before the attention output projection. Other heads recompute normally.

## Bias in Bios

Use a local agent for this example. Replace the script path with your own. Keep biographies local unless you have permission to share them with an agent provider.

```bash
python -m pip install '.[bios]'
decompilebench prepare bias-in-bios runs/bios --device cuda --quick --budget 3
python examples/run_agent.py runs/bios --review --command python /absolute/path/to/my_agent.py
decompilebench finish runs/bios
```

The classifier predicts professor (0) or nurse (1) from a biography. Gender is a spurious correlate of occupation in the training data. The question is whether a program learned under this correlation can guide a single edit that improves the classifier across all four groups.

**Target.** We freeze [Pythia-70M-deduped](https://huggingface.co/EleutherAI/pythia-70m-deduped), average the hidden states after block 4 over nonpadding tokens and fit a linear classifier for one epoch. We use equal numbers of male professors and female nurses from the training split of [Bias in Bios](https://huggingface.co/datasets/LabHC/bias_in_bios). The classifier uses a fixed seed of 42. The [adapter](../decompilebench/bios.py) pins both revisions and records them in `task.json`.

**Agent data.** We sample the agent’s training examples from the classifier’s training set. Validation uses the dataset’s development split and the same two groups. The test split includes 434 examples each of male professors, female professors, male nurses and female nurses. These groups follow the dataset labels. We exclude biographies longer than 512 tokens and deduplicate normalized text and token sequences across splits. The quick profile uses 64 training, 32 validation and 64 test examples with the same classifier.

**Interventions during search.** Each input gets two tests at one of 40 attention heads or five feed-forward layers. We zero the component output or replace it with its output on another biography in the same split. We align tokens from the beginning and fill missing donor positions with zeros. Head swaps occur before the output projection.

**Final edit.** The agent can use [training activations](agent.md#bias-in-bios) to nominate up to 256 first-layer neurons. After selection by validation loss, the evaluator zeros those neurons in the classifier and the corresponding variables in the program. Run `finish` in the preparation environment with the same device and model cache. For a nonempty edit, it replays the classifier and scores the [frozen intervention](protocol.md#debiasing) on the balanced test set. See `debias` in `report.json` for group accuracy before and after the edit, worst-group accuracy and net corrections.

We verified both profiles on an NVIDIA A100 with Python 3.12, PyTorch 2.6.0 (CUDA 12.4), Transformers 4.51.3 and PyArrow 19.0.1.
