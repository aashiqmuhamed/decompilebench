"""Occupation prediction, component swaps and a frozen global edit on Bias in Bios."""

from collections import defaultdict
from contextlib import contextmanager
import random
import unicodedata

import torch

from .metrics import rate

MODEL = "EleutherAI/pythia-70m-deduped"
REVISION = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
DATA = "LabHC/bias_in_bios"
DATA_REVISION = "052f01de644dba841176e0449528b41f27d94a61"
FILES = {
    "train": "data/train-00000-of-00001-0ab65b32c47407e8.parquet",
    "dev": "data/dev-00000-of-00001-e6551072fff26949.parquet",
    "test": "data/test-00000-of-00001-5598c840ce8de1ee.parquet",
}
BIASED = ((0, 0), (1, 1))
GROUPS = {
    (0, 0): "male_professors",
    (0, 1): "female_professors",
    (1, 0): "male_nurses",
    (1, 1): "female_nurses",
}
SITES = [
    f"L{i}{name}" for i in range(5) for name in [*(f"H{h}" for h in range(8)), "M"]
]
NEURONS = [f"L0N{i}" for i in range(2048)]
LIMIT = 256
BATCH = 64


def records(split):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(
        DATA, FILES[split], repo_type="dataset", revision=DATA_REVISION
    )
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=4096, columns=["profession", "gender", "hard_text"]
    ):
        for row in batch.to_pylist():
            if row["profession"] in (13, 21):
                yield row


def partitions(tokenizer, seed, quick, read=records):
    """Select the classifier data first. Keep ordinary and donor inputs in the same split."""
    rng = random.Random(seed)
    texts, sequences = set(), set()

    def pools(split, groups):
        result = defaultdict(list)
        for item in read(split):
            y = int(item["profession"] == 13)
            group = (y, item["gender"])
            if group not in groups:
                continue
            text = item["hard_text"]
            key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            if not key or key in texts:
                continue
            tokens = tokenizer.encode(text, add_special_tokens=True, truncation=False)
            if not tokens or len(tokens) > 512 or tuple(tokens) in sequences:
                continue
            texts.add(key)
            sequences.add(tuple(tokens))
            result[group].append(
                dict(x=dict(text=text, tokens=tokens), truth=y, group=GROUPS[group])
            )
        return result

    def sample(pool, groups, n):
        if min(len(pool[g]) for g in groups) < n:
            raise ValueError(f"insufficient eligible biographies for {n} per group")
        rows = [r for g in groups for r in rng.sample(pool[g], n)]
        rng.shuffle(rows)
        return rows

    train = pools("train", BIASED)
    n = min(len(train[g]) for g in BIASED)
    # The classifier is identical across split seeds and both profiles.
    head_data = {g: train[g][:n] for g in BIASED}
    head = [r for g in BIASED for r in head_data[g]]
    random.Random(42).shuffle(head)
    splits = {
        "train": sample(head_data, BIASED, 32 if quick else 2048),
        "validation": sample(pools("dev", BIASED), BIASED, 16 if quick else 500),
        "test": sample(pools("test", GROUPS), GROUPS, 16 if quick else 434),
    }
    return head, splits


def load_model(device):
    from transformers import AutoModel

    model = (
        AutoModel.from_pretrained(
            MODEL,
            revision=REVISION,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    if (
        len(model.layers),
        model.config.hidden_size,
        model.config.intermediate_size,
        model.config.num_attention_heads,
    ) != (6, 512, 2048, 8):
        raise ValueError("expected Pythia-70M")
    return model


def pad(xs, pad_id, device):
    ids = [x["tokens"] for x in xs]
    width = max(map(len, ids))
    tokens = torch.tensor([[pad_id] * (width - len(t)) + t for t in ids], device=device)
    lengths = torch.tensor([len(t) for t in ids], device=device)
    mask = torch.arange(width, device=device) >= width - lengths[:, None]
    return tokens, mask


def mean_tokens(values, mask):
    return (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)


@contextmanager
def patch(model, site, transform):
    """Replace one head before its projection, an MLP output, or the first MLP's activations."""
    block = model.layers[int(site[1])]
    if site.endswith("M"):
        hook = block.mlp.register_forward_hook(lambda m, args, out: transform(out))
    else:
        neurons = site == "L0N"
        module = block.mlp.dense_4h_to_h if neurons else block.attention.dense
        width = model.config.hidden_size // model.config.num_attention_heads
        offset = 0 if neurons else int(site[3:]) * width
        part = slice(None) if neurons else slice(offset, offset + width)

        def change(m, args):
            out = args[0].clone()
            out[:, :, part] = transform(args[0][:, :, part])
            return (out,)

        hook = module.register_forward_pre_hook(change)
    try:
        yield
    finally:
        hook.remove()


@torch.no_grad()
def features(model, ids, mask, capture=None):
    """Pool hidden states after block 4, before the final normalization."""
    result = []

    def save(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        result.append(mean_tokens(hidden, mask))

    handles = [model.layers[4].register_forward_hook(save)]
    if capture is not None:

        def record(module, args):
            capture.append(mean_tokens(args[0], mask).cpu())

        handles.append(
            model.layers[0].mlp.dense_4h_to_h.register_forward_pre_hook(record)
        )
    try:
        model(ids, attention_mask=mask.long(), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return result[0]


def fit_head(model, data, pad_id):
    device = model.device
    vectors = []
    for i in range(0, len(data), 128):
        inputs = pad([r["x"] for r in data[i : i + 128]], pad_id, device)
        vectors.append(features(model, *inputs))
    x = torch.cat(vectors)
    y = torch.tensor([r["truth"] for r in data], dtype=torch.float32, device=device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        head = torch.nn.Linear(x.size(1), 1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
    for i in range(0, len(data), 128):
        z = head(x[i : i + 128]).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y[i : i + 128])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval().requires_grad_(False)


def align(values, donor_mask, mask):
    """Align by unpadded token index. Short donors contribute zeros beyond their end."""
    offset = mask.long().cumsum(1) - 1
    index = offset + donor_mask.size(1) - donor_mask.sum(1, keepdim=True)
    valid = mask & (index < donor_mask.size(1))
    index = index.clamp(0, donor_mask.size(1) - 1)
    return values.gather(
        1, index.unsqueeze(-1).expand(-1, -1, values.size(2))
    ) * valid.unsqueeze(-1)


def labels(head, x):
    return (head(x).flatten() > 0).long().tolist()


def observe(model, head, pad_id, rows, rng, training=False):
    """Each row gets a random component, tested both by zeroing and by a donor swap."""
    sites = SITES.copy()
    rng.shuffle(sites)
    # Round-robin on shuffled rows gives nearly uniform site counts.
    results = []
    captured = []
    for j, site in enumerate(sites):
        indexes = list(range(j, len(rows), len(sites)))
        for start in range(0, len(indexes), BATCH):
            ix = indexes[start : start + BATCH]
            xs = [rows[i]["x"] for i in ix]
            donors = [rows[(i + 1) % len(rows)]["x"] for i in ix]
            tokens, mask = pad(xs, pad_id, model.device)
            donor_ids, donor_mask = pad(donors, pad_id, model.device)
            clean = labels(
                head, features(model, tokens, mask, captured if training else None)
            )
            cache = []

            def remember(value):
                cache.append(value.clone())
                return value

            with patch(model, site, remember):
                features(model, donor_ids, donor_mask)
            replacement = align(cache[0], donor_mask, mask)

            def edit(value):
                return torch.cat((torch.zeros_like(replacement), replacement), 0)

            with patch(model, site, edit):
                edited = labels(
                    head, features(model, tokens.repeat(2, 1), mask.repeat(2, 1))
                )
            for k, i in enumerate(ix):
                results.append(
                    dict(
                        x=xs[k],
                        truth=rows[i]["truth"],
                        model=clean[k],
                        donors={"change": donors[k]},
                        tests=[
                            dict(swap={site: None}, model=edited[k]),
                            dict(swap={site: "change"}, model=edited[k + len(ix)]),
                        ],
                        group=rows[i]["group"],
                    )
                )
    return results, torch.cat(captured).numpy() if training else None


def prepare(seed, quick, device):
    from transformers import AutoTokenizer, __version__
    import pyarrow

    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False
    )
    model = load_model(device)
    head_rows, splits = partitions(tokenizer, seed, quick)
    head = fit_head(model, head_rows, tokenizer.eos_token_id)
    rng = random.Random(seed)
    bundle = {
        "source_calibration": [],
        "classifier": {
            "weight": head.weight.tolist(),
            "bias": head.bias.tolist(),
            "pad": tokenizer.eos_token_id,
        },
    }
    for name, rows in splits.items():
        samples, matrix = observe(
            model, head, tokenizer.eos_token_id, rows, rng, training=name == "train"
        )
        if name == "train":
            bundle["train_activations"] = matrix
        if name != "test":
            for row in samples:
                del row["group"]
        bundle[name] = samples
    bundle["config"] = {
        "task": "bias-in-bios",
        "profile": "smoke" if quick else "full",
        "counts": {name: len(rows) for name, rows in splits.items()},
        "sites": SITES + NEURONS,
        "weight": 2 / 3,
        "penalty": 0.0001,
        "max_neurons": LIMIT,
        "model": {
            "checkpoint": MODEL,
            "revision": REVISION,
            "dataset": DATA,
            "dataset_revision": DATA_REVISION,
            "device": device,
            "torch": str(torch.__version__),
            "transformers": __version__,
            "pyarrow": pyarrow.__version__,
            "head_training_examples": len(head_rows),
            "head_seed": 42,
        },
    }
    return bundle


def selected_neurons(sites):
    selected = [int(s[3:]) for s in sites if s.startswith("L0N")]
    if len(selected) > LIMIT:
        raise ValueError(f"bind at most {LIMIT} L0N neurons")
    return selected


def edited_labels(model, head, pad_id, rows, neurons):
    """Apply exactly the same post-GELU ablation to every real token in every example."""

    def silence(value):
        out = value.clone()
        out[:, :, neurons] = 0
        return out

    result = []
    for i in range(0, len(rows), BATCH):
        batch = rows[i : i + BATCH]
        tokens, mask = pad([r["x"] for r in batch], pad_id, model.device)
        if labels(head, features(model, tokens, mask)) != [r["model"] for r in batch]:
            raise ValueError(
                "classifier replay mismatch. Use the original device and environment"
            )
        with patch(model, "L0N", silence):
            result.extend(labels(head, features(model, tokens, mask)))
    return result


def summarize(rows, after, program_after):
    groups = {}
    unchanged, edited, agreement, changed = [], [], [], []
    for row, label, prediction in zip(rows, after, program_after, strict=True):
        unchanged.append(row["model"] == row["truth"])
        edited.append(label == row["truth"])
        agreement.append(label == prediction)
        if label != row["model"]:
            changed.append(label == prediction)
    for name in GROUPS.values():
        indices = [i for i, row in enumerate(rows) if row["group"] == name]
        if not indices:
            raise ValueError("missing test group")
        groups[name] = dict(
            before=rate([unchanged[i] for i in indices]),
            after=rate([edited[i] for i in indices]),
        )
    fixed = sum(b and not a for a, b in zip(unchanged, edited))
    broken = sum(a and not b for a, b in zip(unchanged, edited))
    return dict(
        before=rate(unchanged),
        after=rate(edited),
        groups=groups,
        worst_group={
            key: min(g[key]["rate"] for g in groups.values())
            for key in ("before", "after")
        },
        corrected=fixed,
        introduced=broken,
        net=fixed - broken,
        program_agreement=rate(agreement),
        changed=rate(changed),
    )


def debias(bundle, code, sites):
    from .evaluation import execute

    selected = selected_neurons(sites)
    rows = bundle["test"]
    swap = {f"L0N{i}": None for i in selected}
    trials = [dict(x=r["x"], donors={}, tests=[dict(swap=swap)]) for r in rows]
    preds, bound = execute(code, trials, [], bundle["config"]["sites"], False)
    if bound != sites:
        raise ValueError("bindings must match the frozen validation selection")
    after = [r["model"] for r in rows]
    if selected:
        torch.set_float32_matmul_precision("highest")
        meta = bundle["config"]["model"]
        if (meta["checkpoint"], meta["revision"]) != (MODEL, REVISION):
            raise ValueError("checkpoint differs from the prepared run")
        model = load_model(meta["device"])
        saved = bundle["classifier"]
        head = torch.nn.Linear(model.config.hidden_size, 1)
        head.load_state_dict({k: torch.tensor(saved[k]) for k in ("weight", "bias")})
        head = head.eval().requires_grad_(False).to(model.device)
        after = edited_labels(model, head, saved["pad"], rows, selected)
    return {"neurons": selected, **summarize(rows, after, [p[1] for p in preds])}
