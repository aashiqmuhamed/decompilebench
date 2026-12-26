"""Offline checks with synthetic biographies and a randomly initialized transformer."""

from collections import Counter
import random

import pytest

from decompilebench import data, evaluation as ev
from examples.run_agent import stage

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
bios = pytest.importorskip("decompilebench.bios")


def test_partition_groups_and_duplicates():
    class Tokenizer:
        def encode(self, text, **kwargs):
            if text == "same tokens":
                text = "train-0-0-0"
            return list(text.encode())

    def records(split):
        if split != "train":
            for text in [" Train-0-0-0  ", "same tokens", "", "x" * 513]:
                yield dict(hard_text=text, profession=21, gender=0)
        count = 32 if split == "train" else 16
        for y, g in bios.GROUPS:
            for i in range(count):
                yield dict(
                    hard_text=f"{split}-{y}-{g}-{i}",
                    profession=13 if y else 21,
                    gender=g,
                )

    head, splits = bios.partitions(Tokenizer(), 7, True, records)
    assert len(head) == 64
    seen = set()
    for split, rows in splits.items():
        groups = bios.GROUPS if split == "test" else bios.BIASED
        n = 32 if split == "train" else 16
        assert Counter(r["group"] for r in rows) == {bios.GROUPS[g]: n for g in groups}
        tokens = {tuple(r["x"]["tokens"]) for r in rows}
        assert len(tokens) == len(rows) and seen.isdisjoint(tokens)
        assert all(
            r["x"]["text"].startswith("dev" if split == "validation" else split)
            for r in rows
        )
        seen.update(tokens)
    assert bios.partitions(Tokenizer(), 7, True, records) == (head, splits)


def test_align_uses_real_positions():
    values = torch.tensor([[0, 2, 3], [4, 5, 6]]).unsqueeze(-1)
    donor_mask = values.squeeze(-1).bool()
    mask = torch.tensor([[False, True, True, True], [False, False, True, True]])
    aligned = bios.align(values, donor_mask, mask)
    assert aligned.squeeze(-1).tolist() == [[0, 2, 3, 0], [0, 0, 4, 5]]


@pytest.fixture()
def small_model():
    t = pytest.importorskip("transformers")
    config = t.GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=2048,
        num_attention_heads=8,
        num_hidden_layers=6,
        rotary_pct=0.5,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        return t.GPTNeoXModel(config).eval().requires_grad_(False)


def test_hooks_and_replay(small_model):
    rows = [
        {"x": {"tokens": tokens}, "truth": i, "group": "synthetic"}
        for i, tokens in enumerate([[1, 2, 3], [5, 6]])
    ]
    model = small_model
    ids, mask = bios.pad([r["x"] for r in rows], 0, "cpu")
    capture = []
    clean = bios.features(model, ids, mask, capture)
    assert capture[0].shape == (2, 2048)
    for site in ["L0M", "L4H7", "L0N"]:
        with bios.patch(model, site, torch.zeros_like):
            assert not torch.equal(clean, bios.features(model, ids, mask))
        torch.testing.assert_close(clean, bios.features(model, ids, mask))
    head = bios.fit_head(model, rows, 0)
    observed, matrix = bios.observe(model, head, 0, rows, random.Random(7), True)
    np.testing.assert_allclose(matrix, capture[0].numpy(), atol=1e-6)
    assert all(len(r["tests"]) == 2 for r in observed)
    assert bios.edited_labels(model, head, 0, observed, []) == [
        r["model"] for r in observed
    ]
    observed[0]["model"] ^= 1
    with pytest.raises(ValueError, match="replay mismatch"):
        bios.edited_labels(model, head, 0, observed, [1])


def bundle():
    public = dict(
        x={"text": "train", "tokens": [1]},
        model=0,
        truth=0,
        donors={},
        tests=[dict(swap={"L0H0": None}, model=0)],
    )
    test = [
        {
            **public,
            "x": {"text": "private test", "tokens": [2]},
            "truth": y,
            "model": g,
            "group": group,
        }
        for (y, g), group in bios.GROUPS.items()
    ]
    return dict(
        config=dict(
            task="bias-in-bios",
            sites=bios.SITES + bios.NEURONS,
            weight=2 / 3,
            penalty=0.0001,
            model=dict(checkpoint=bios.MODEL, revision=bios.REVISION, device="cpu"),
        ),
        source_calibration=[],
        train=[public],
        validation=[public],
        test=test,
        train_activations=np.ones((1, 2048), dtype=np.float32),
        classifier={"weight": [[0.0] * 32], "bias": [0.0], "pad": 0},
    )


def test_stage_exposes_only_training(tmp_path):
    root = tmp_path / "run"
    ev.setup(root, bundle(), 1, 12)
    work = tmp_path / "work"
    work.mkdir()
    stage(work, root, *ev.load(root))
    assert np.load(work / "activations.npy", allow_pickle=False).shape == (1, 2048)
    assert all(b"private test" not in f.read_bytes() for f in work.iterdir())
    assert "classifier" not in ev.read(work / "task.json")
    (root / "agent" / "activations.npy").write_bytes(b"modified")
    with pytest.raises(ValueError, match="activations changed"):
        stage(work, root, *ev.load(root))


def test_winning_edit_only(tmp_path, monkeypatch, small_model):
    run = tmp_path / "run"
    candidate = tmp_path / "candidate.py"
    ev.setup(run, bundle(), 2, 2)
    calls = []

    def edited(model, head, pad, rows, neurons):
        assert ev.load(run)[0]["closed"]
        calls.append(neurons)
        return [1, 0, 1, 1]

    monkeypatch.setattr(bios, "load_model", lambda device: small_model)
    monkeypatch.setattr(bios, "edited_labels", edited)
    for i in (0, 1):
        candidate.write_text(
            f"def bind(c): return ['L0N{i}']\n"
            "def encode(x, s): return {s[0]: 1}\n"
            f"def decode(x, z): return {i} if sum(z.values()) else 1\n"
        )
        trial = ev.submit(run, candidate)
        assert "debias" not in trial and calls == []
    report = ev.finish(run)
    d = report["debias"]
    assert report["selected"]["attempt"] == 1
    assert d["neurons"] == [0]
    assert d["corrected"] == 2 and d["introduced"] == d["net"] == 1
    assert d["before"]["rate"] == 0.5 and d["after"]["rate"] == 0.75
    assert d["changed"]["total"] == 3 and d["program_agreement"]["matched"] == 3
    assert d["groups"]["female_professors"]["after"]["rate"] == 1
    assert d["worst_group"]["after"] == 0
    assert ev.finish(run) == report and calls == [[0]]


def test_no_edit_and_neuron_limit(tmp_path):
    root = tmp_path / "run"
    ev.setup(root, bundle(), 2, 3)
    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        "def bind(c): return ['L0N'+str(i) for i in range(257)]\n"
        "def encode(x, s): return dict.fromkeys(s, 1)\n"
        "def decode(x, z): return 0\n"
    )
    with pytest.raises(ValueError, match="at most 256"):
        ev.submit(root, candidate)
    candidate.write_text("def predict(x): return 0\n")
    ev.submit(root, candidate)
    d = ev.finish(root)["debias"]
    assert d["before"] == d["after"] and d["net"] == 0
    assert d["changed"]["rate"] is None and not d["neurons"]
    with pytest.raises(ValueError, match="reuse"):
        data.prepare("bias-in-bios", 42, quick=True, reuse=True)
