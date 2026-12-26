import random
import pytest

torch = pytest.importorskip("torch")
tiny = pytest.importorskip("decompilebench.tiny")


def test_induction_schedule_and_disjoint_originals_and_donors():
    seen = set()
    a = tiny.examples(random.Random(27), "induction", 16, seen)
    used = set(seen)
    b = tiny.examples(random.Random(28), "induction", 16, seen)
    assert not used & {tuple(x) for r in b for x in [r["x"], *r["donors"].values()]}
    m = tiny.train("induction", 1, 2, seen)
    tiny.observe(m, a)
    tiny.observe(m, b, heldout=True)
    assert len(a[0]["tests"]) == 32 and len(b[0]["tests"]) == 38
    assert all(
        t["model"] == r["model"]
        for r in b
        for t in r["tests"]
        if "identity" in t["swap"].values()
    )


def test_lookup_calibration():
    from decompilebench.data import calibration

    rows = tiny.examples(random.Random(2), "lookup", 4, set())
    m = tiny.train("lookup", 2, 1, set())
    tiny.observe(m, rows)
    effects = calibration(rows, tiny.HEADS)
    assert set(effects[0]["effects"]) == set(tiny.HEADS)
    assert len(rows[0]["tests"]) == 14


def test_gemma_hooks_recompute_and_cleanup():
    transformers = pytest.importorskip("transformers")
    from decompilebench.lm import LanguageModel, parse

    cfg = transformers.Gemma2Config(
        vocab_size=32,
        hidden_size=24,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=12,
        num_hidden_layers=2,
    )
    cfg._attn_implementation = "eager"
    lm = LanguageModel.__new__(LanguageModel)
    lm.model = transformers.Gemma2ForCausalLM(cfg).eval()
    x = torch.tensor([[1, 2, 3]])

    def run():
        return lm.model(x, use_cache=False).logits

    clean = run()
    for site in ("L0H1", "L1M"):
        with lm.patch(site, 3, x):
            torch.testing.assert_close(clean, run())
        with lm.patch(site, 3, None):
            assert not torch.equal(clean, run())
        torch.testing.assert_close(clean, run())
    assert parse("1,143,499") == 1143499 and parse("no") == "text:no"


def test_neox_swaps_are_real_and_hooks_are_removed():
    transformers = pytest.importorskip("transformers")
    from decompilebench.pythia import measure, example

    cfg = transformers.GPTNeoXConfig(
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=8,
        intermediate_size=64,
        num_hidden_layers=6,
        rotary_pct=0.5,
    )
    cfg._attn_implementation = "eager"
    model = transformers.GPTNeoXForCausalLM(cfg).eval()

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [ord(ch) % 64 for ch in text]

    row = example(random.Random(17), set())
    measure(model, Tokenizer(), list(range(10)), row, random.Random(33), True)
    assert len(row["tests"]) == 60
    assert any(abs(t["shift"]) > 1e-8 for t in row["tests"][:48])
    assert all(
        not block.attention.dense._forward_pre_hooks for block in model.gpt_neox.layers
    )


def test_qwen_generation_and_answer_tags():
    from types import SimpleNamespace
    from decompilebench.lm import LanguageModel, prompt

    lm = LanguageModel.__new__(LanguageModel)
    lm.task = "qwen-max"
    text, tail = prompt(lm.task, [4, 7, 1, 4, 2, 0])
    assert "largest number" in text and "f(xs) =" in text and not tail

    class Model:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=[9])

        def __call__(self, ids, use_cache):
            logits = torch.zeros(1, 1, 10)
            logits[0, 0, 9 if ids.shape[1] > 3 else 7] = 1
            return SimpleNamespace(logits=logits)

    lm.model = Model()
    lm.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(str, ids)))
    assert lm.answer(torch.tensor([[1, 2, 3]])) == 7


def test_observe_gemma_repair():
    from types import SimpleNamespace
    from decompilebench.lm import LanguageModel

    layer = torch.nn.Identity()
    lm = LanguageModel.__new__(LanguageModel)
    lm.tokens = lambda x: torch.tensor([[1, 2, 3]])
    lm.model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))] * 17
        )
    )
    lm.answer = lambda ids: int(4 * layer(torch.ones(1, 9, 7000)).sum().item())
    out = lm.observe({"x": [2, 3], "donors": {}}, random.Random(1), repair=True)
    assert len(out["actions"]) == 13
    assert out["actions"]["L16N5109*0.25"] == out["model"] - 15
    assert not layer._forward_pre_hooks
