"""Optional frozen language models. Downloaded by the operator, never shipped in this kit."""

import re
from contextlib import contextmanager
import torch

MODELS = {
    "gemma-add": ("google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"),
    "qwen-max": (
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "2e1fd397ee46e1388853d2af2c993145b0f1098a",
    ),
}
FUNCTION = """def f(xs):
    best = xs[0]
    for x in xs[1:]:
        if x > best:
            best = x
    return best"""


def prompt(task, x):
    if task == "qwen-max":
        return (
            "What does this Python function return on the given input? "
            "Reply with only one integer. Do not explain. "
            "This function returns the largest number in xs.\n\n"
            f"{FUNCTION}\n\nxs = {x}\nf(xs) ="
        ), ""
    a, b = x
    return f"Just give me the answer, no commas.\n{a} + {b}", f"{a} + {b} = "


def parse(text):
    text = text.strip()
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)[.!]?", text):
        return int(text.rstrip(".!").replace(",", ""))
    return "text:" + text


class LanguageModel:
    def __init__(self, task, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

        name, rev = MODELS[task]
        self.task = task
        self.tokenizer = AutoTokenizer.from_pretrained(
            name, revision=rev, trust_remote_code=False
        )
        dtype = (
            torch.bfloat16
            if device.startswith("cuda") and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                name,
                revision=rev,
                torch_dtype=dtype,
                attn_implementation="eager",
                trust_remote_code=False,
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
        self.meta = {
            "checkpoint": name,
            "revision": rev,
            "dtype": str(dtype),
            "device": device,
            "torch": str(torch.__version__),
            "transformers": __version__,
        }
        cfg = self.model.config
        self.sites = (
            [
                f"L{i}{h}"
                for i in range(cfg.num_hidden_layers)
                for h in [*(f"H{j}" for j in range(cfg.num_attention_heads)), "M"]
            ]
            if task == "gemma-add"
            else []
        )

    def tokens(self, x):
        text, tail = prompt(self.task, x)
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if tail:
            ids += self.tokenizer.encode(tail, add_special_tokens=False)
        return torch.tensor([ids], device=self.model.device)

    @contextmanager
    def patch(self, site, n, donor):
        layer, kind = re.fullmatch(r"L(\d+)(H\d+|M)", site).groups()
        block = self.model.model.layers[int(layer)]
        if kind == "M":
            part = slice(None)
        else:
            h = int(kind[1:])
            width = self.model.config.head_dim
            part = slice(h * width, (h + 1) * width)
        cached = None

        def change(t):
            nonlocal cached
            if donor is not None and cached is None:
                cached = t[:, :n, part].clone()
                return t
            out = t.clone()
            out[:, :n, part] = 0 if donor is None else cached
            return out

        if kind == "M":
            hook = block.mlp.register_forward_hook(lambda m, args, out: change(out))
        else:
            hook = block.self_attn.o_proj.register_forward_pre_hook(
                lambda m, args: (change(args[0]),)
            )
        try:
            if donor is not None:
                if donor.size(1) != n:
                    raise ValueError("donor and original prompts differ in length")
                self.model(donor, use_cache=False)
                if cached is None:
                    raise RuntimeError("component hook did not run")
            yield
        finally:
            hook.remove()

    @torch.inference_mode()
    def answer(self, ids):
        generated = []
        eos = self.model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        for _ in range(32):
            nxt = int(self.model(ids, use_cache=False).logits[0, -1].argmax())
            if nxt in stop:
                return parse(self.tokenizer.decode(generated, skip_special_tokens=True))
            generated.append(nxt)
            ids = torch.cat([ids, ids.new_tensor([[nxt]])], dim=1)
        return "truncated:" + self.tokenizer.decode(generated, skip_special_tokens=True)

    @torch.inference_mode()
    def observe(self, row, rng, repair=False):
        ids = self.tokens(row["x"])
        row["model"] = self.answer(ids)
        if repair:
            row.pop("donors")
            row["actions"] = {"none": row["model"]}
            for neuron in (5109, 3862, 6850):
                for factor in (0.25, 0.5, 1.5, 1.75):

                    def scale(module, args):
                        a = args[0].clone()
                        # Five successive next-token computations, including prompt end.
                        a[:, ids.size(1) - 1 : ids.size(1) + 4, neuron] *= factor
                        return (a,)

                    hook = self.model.model.layers[
                        16
                    ].mlp.down_proj.register_forward_pre_hook(scale)
                    try:
                        row["actions"][f"L16N{neuron}*{factor}"] = self.answer(ids)
                    finally:
                        hook.remove()
        elif self.sites:
            for site, key in zip(rng.sample(self.sites, 2), (None, "change")):
                donor = self.tokens(row["donors"][key]) if key else None
                with self.patch(site, ids.size(1), donor):
                    row["tests"].append(
                        {"swap": {site: key}, "model": self.answer(ids)}
                    )
        return row
