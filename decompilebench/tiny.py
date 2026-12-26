"""Fresh CPU transformer targets. Nothing in this module predicts a target by proxy."""

import itertools
import random

import torch
from torch import nn
from torch.nn import functional as F

HEADS = ("L0H0", "L0H1", "L1H0", "L1H1")


def sample(rng, task, length):
    if task == "lookup":
        letters = rng.sample(range(10, 32), 8)
        digits = rng.choices(range(10), k=8)
        j = rng.randrange(1, 8)
        x = [t for pair in zip(letters, digits) for t in pair] + [letters[j]]
        return x, digits[j - 1], 2 * j - 1
    q, answer = rng.sample(range(1, 32), 2)
    pos = rng.randrange(1, length - 2)
    x = [0] + rng.choices([t for t in range(1, 32) if t != q], k=length - 2) + [q]
    x[pos : pos + 2] = [q, answer]
    return x, answer, pos + 1


def examples(rng, task, n, seen):
    rows = []
    for i in range(n):
        while True:
            x, answer, pos = sample(rng, task, (12, 16, 20)[i % 3])
            other = x.copy()
            other[pos] = rng.choice(
                [
                    t
                    for t in (range(10) if task == "lookup" else range(1, 32))
                    if t not in (answer, x[-1])
                ]
            )
            donors = {"change": other}
            if task == "induction":
                masked, noise = x.copy(), x.copy()
                masked[pos - 1] = rng.choice([t for t in range(1, 32) if t != x[-1]])
                j = next(k for k in range(1, len(x) - 1) if k not in (pos - 1, pos))
                noise[j] = rng.choice(
                    [t for t in range(1, 32) if t not in (x[j], x[-1])]
                )
                donors.update(identity=x, match=masked, noise=noise)
            group = {tuple(y) for y in [x, *donors.values()]}
            if seen.isdisjoint(group):
                seen.update(group)
                rows.append(dict(x=x, truth=answer, donors=donors))
                break
    return rows


def patches(task, heldout):
    if task == "lookup":
        for k in (1, 2, 3):
            for sites in itertools.combinations(HEADS, k):
                yield dict.fromkeys(sites, "change")
        return
    for head in HEADS:
        for donor in ("identity", "change", "match", "noise", None):
            yield {head: donor}
    for a, b in itertools.combinations(HEADS, 2):
        yield {a: "change", b: "change"}
        yield {a: None, b: None}
        if heldout:
            yield {a: "change", b: "match"}


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.qkv = nn.Linear(w, 3 * w)
        self.project = nn.Linear(w, w)
        self.mlp = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, w * 2), nn.GELU(), nn.Linear(w * 2, w)
        )

    def forward(self, x, layer, edits, cache):
        b, n, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(b, n, 3, 2, w // 2)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        hs = F.scaled_dot_product_attention(q, k, v, is_causal=True).unbind(1)
        outputs = []
        for j, h in enumerate(hs):
            key = f"L{layer}H{j}"
            cache[key] = h
            outputs.append(edits.get(key, h))
        x = x + self.project(torch.cat(outputs, dim=-1))
        return x + self.mlp(x)


class Target(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.word = nn.Embedding(32, 48)
        self.position = nn.Embedding(20, 48)
        self.blocks = nn.ModuleList([Block(48), Block(48)])
        self.read = nn.Sequential(
            nn.LayerNorm(48), nn.Linear(48, 10 if task == "lookup" else 32)
        )

    def forward(self, tokens, edits=None):
        x = self.word(tokens) + (0.4 if self.task == "lookup" else 1.0) * self.position(
            torch.arange(tokens.size(1))
        )
        cache = {}
        for i, b in enumerate(self.blocks):
            x = b(x, i, edits or {}, cache)
        return self.read(x[:, -1]), cache


def train(task, seed, steps, excluded):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Target(task)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(steps):
        batch = []
        while len(batch) < 48:
            x, y, _ = sample(rng, task, (12, 16, 20)[step % 3])
            if tuple(x) not in excluded:
                batch.append((x, y))
        data, labels = zip(*batch)
        loss = F.cross_entropy(model(torch.tensor(data))[0], torch.tensor(labels))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def observe(model, rows, heldout=False, repair=False):
    """Batch the clean passes by sequence length. Replace full head outputs for induction."""
    for length in sorted({len(r["x"]) for r in rows}):
        same = [r for r in rows if len(r["x"]) == length]
        for start in range(0, len(same), 64):
            group = same[start : start + 64]
            t = torch.tensor([r["x"] for r in group])
            clean, cache = model(t)
            for r, y in zip(group, clean.argmax(1).tolist()):
                r.update(model=y, tests=[])
            if repair:
                for r in group:
                    r.pop("donors")
                    r["actions"] = {"none": r["model"]}
                for site in HEADS:
                    for factor in (0, 0.5, 1.5):
                        y, _ = model(t, {site: factor * cache[site]})
                        for r, z in zip(group, y.argmax(1).tolist()):
                            r["actions"][f"{site}*{factor}"] = z
                continue
            src = {
                k: model(torch.tensor([r["donors"][k] for r in group]))[1]
                for k in group[0]["donors"]
            }
            for patch in patches(model.task, heldout):
                edits = {}
                for h, key in patch.items():
                    value = torch.zeros_like(cache[h]) if key is None else src[key][h]
                    if model.task == "lookup":
                        value = torch.cat([cache[h][:, :-1], value[:, -1:]], dim=1)
                    edits[h] = value
                logits, _ = model(t, edits)
                for i, r in enumerate(group):
                    test = {"swap": patch, "model": int(logits[i].argmax())}
                    if model.task == "lookup" and len(patch) == 1:
                        a, b = (
                            r["truth"],
                            r["donors"]["change"][
                                2 * r["x"][::2].index(r["x"][-1]) - 1
                            ],
                        )
                        test["shift"] = float(
                            (logits[i, b] - logits[i, a]) - (clean[i, b] - clean[i, a])
                        )
                    r["tests"].append(test)
    return rows
