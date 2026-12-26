"""Transfer on two operator-selected Pythia-70M checkpoints."""

from contextlib import ExitStack
import random
import string
import torch

from .data import calibration

SITES = [f"L{i}H{j}" for i in range(6) for j in range(8)]


def example(rng, seen):
    while True:
        keys = "".join(rng.sample(string.ascii_uppercase, 8))
        if keys not in seen:
            seen.add(keys)
            break
    d = rng.sample(range(10), 8)
    j = rng.randrange(2, 6)
    alt = d.copy()
    alt[j - 1] = rng.choice([i for i in range(10) if i not in d])

    def build(values):
        return {"keys": keys, "digits": values, "query": keys[j]}

    return {
        "x": build(d),
        "truth": d[j - 1],
        "donors": {"change": build(alt)},
        "tests": [],
    }


def tokens(tok, x):
    text = (
        " Map :"
        + "".join(f" {key} {val}" for key, val in zip(x["keys"], x["digits"]))
        + " "
        + x["query"]
    )
    return tok.encode(text, add_special_tokens=False)


def finetune(model, tok, digits, steps, seed, seen):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for _ in range(steps):
        batch = [example(rng, seen) for _ in range(32)]
        data = torch.tensor([tokens(tok, r["x"]) for r in batch], device=model.device)
        labels = torch.tensor([digits[r["truth"]] for r in batch], device=model.device)
        logits = model(data, use_cache=False).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


@torch.inference_mode()
def measure(model, tok, digits, row, rng, singles):
    x = row["x"]
    donor = row["donors"]["change"]
    original = torch.tensor([tokens(tok, x)], device=model.device)
    other = torch.tensor([tokens(tok, donor)], device=model.device)

    def answer(logits):
        token = int(logits.argmax())
        return digits.index(token) if token in digits else -1

    clean = model(original, use_cache=False).logits[0, -1]
    row["model"] = answer(clean)
    masks = [[i] for i in range(48)] if singles else []
    masks.extend(rng.sample(range(48), k) for k in (12, 24, 36) for _ in range(4))
    mask = torch.zeros(len(masks), 48, dtype=torch.bool, device=model.device)
    for i, group in enumerate(masks):
        mask[i, group] = True
    saved = {}
    capturing = True

    def make_hook(layer):
        def hook(module, args):
            states = args[0]
            if capturing:
                saved[layer] = states[0, -1].reshape(8, -1).clone()
                return None
            out = states.clone()
            selected = mask[:, layer * 8 : layer * 8 + 8].unsqueeze(-1)
            out[:, -1] = torch.where(
                selected, saved[layer], states[:, -1].reshape(len(masks), 8, -1)
            ).flatten(1)
            return (out,)

        return hook

    with ExitStack() as stack:
        for i, block in enumerate(model.gpt_neox.layers):
            handle = block.attention.dense.register_forward_pre_hook(make_hook(i))
            stack.callback(handle.remove)
        model(other, use_cache=False)
        capturing = False
        after = model(original.repeat(len(masks), 1), use_cache=False).logits[:, -1]
    a = digits[row["truth"]]
    b = digits[donor["digits"][x["keys"].index(x["query"]) - 1]]
    for group, logits in zip(masks, after):
        test = {"swap": {SITES[i]: "change" for i in group}, "model": answer(logits)}
        if len(group) == 1:
            test["shift"] = float((logits[b] - logits[a]) - (clean[b] - clean[a]))
        row["tests"].append(test)


def prepare_pair(source, target, seed, quick, device, steps):
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    if not source or not target or source == target or steps < 0:
        raise ValueError(
            "specify distinct --source and --target checkpoints and nonnegative --finetune-steps"
        )
    rng = random.Random(seed)
    sizes = [32, 8, 16, 32, 16] if quick else [96, 32, 512, 32, 512]
    counts = dict(zip(("train", "validation", "test", "cal", "transfer"), sizes))
    seen = set()
    bundle = {k: [example(rng, seen) for _ in range(n)] for k, n in counts.items()}
    versions = []
    for idx, (name, splits) in enumerate(
        [(source, ("train", "validation", "test")), (target, ("cal", "transfer"))]
    ):
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        codes = [tok.encode(f" {i}", add_special_tokens=False) for i in range(10)]
        if any(len(c) != 1 for c in codes):
            raise ValueError("need single-token digits")
        digits = [c[0] for c in codes]
        model = (
            AutoModelForCausalLM.from_pretrained(
                name,
                attn_implementation="eager",
                trust_remote_code=False,
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
        if (
            model.config.model_type,
            model.config.num_hidden_layers,
            model.config.num_attention_heads,
        ) != ("gpt_neox", 6, 8):
            raise ValueError("expected Pythia-70M architecture")
        versions.append(getattr(model.config, "_commit_hash", None))
        if steps:
            finetune(model, tok, digits, steps, idx + 1, seen)
        for key in splits:
            for i, row in enumerate(bundle[key]):
                measure(
                    model, tok, digits, row, rng, key in ("train", "cal") and i < 32
                )
        del model
    bundle["source_calibration"] = calibration(bundle["train"][:32], SITES)
    bundle["target_calibration"] = calibration(bundle.pop("cal"), SITES)
    bundle["config"] = {
        "task": "pythia-lookup",
        "profile": "smoke" if quick else "full",
        "counts": {k: counts[k] for k in ("train", "validation", "test")},
        "sites": SITES,
        "weight": 0.5,
        "penalty": 0.0001,
        "model": {
            "architecture": "pythia-70m",
            "finetune_steps": steps,
            "torch": str(torch.__version__),
            "transformers": __version__,
        },
    }
    bundle["checkpoints"] = {"ids": [source, target], "revisions": versions}
    return bundle
