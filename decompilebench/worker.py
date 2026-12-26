"""One local candidate per process. Process separation is NOT a security sandbox."""

import contextlib
import copy
import json
import runpy
import sys


def zero(value):
    if isinstance(value, (float, int)):
        return type(value)(0)
    if isinstance(value, list):
        return [zero(v) for v in value]
    if isinstance(value, tuple):
        return tuple(zero(v) for v in value)
    if isinstance(value, dict):
        return {k: zero(v) for k, v in value.items()}
    return value * 0


def invoke(module, request):
    rows = request["examples"]
    if request["repair"]:
        return {
            "answers": [module["choose"](r["x"], r["truth"]) for r in rows],
            "sites": [],
        }
    if "predict" in module:
        answers = []
        for row in rows:
            pred = module["predict"](row["x"])
            answers.append([pred] * (1 + len(row["patches"])))
        return {"sites": [], "answers": answers}
    sites = module["bind"](request["calibration"])
    if (
        not isinstance(sites, list)
        or any(type(h) is not str for h in sites)
        or len(set(sites)) != len(sites)
    ):
        raise ValueError("bind must return a list of distinct site names")
    if not set(sites).issubset(request["sites"]):
        raise ValueError("unknown binding")

    def encode(x):
        values = module["encode"](copy.deepcopy(x), sites.copy())
        if not isinstance(values, dict) or set(values) != set(sites):
            raise ValueError("encode must return one value per bound site")
        return values

    answers = []
    for row in rows:
        original = encode(row["x"])
        donors = {k: encode(v) for k, v in row["donors"].items()}
        predictions = []
        for patch in [{}, *row["patches"]]:
            slots = copy.deepcopy(original)
            for site, donor in patch.items():
                if site in slots:
                    slots[site] = (
                        zero(slots[site])
                        if donor is None
                        else copy.deepcopy(donors[donor][site])
                    )
            predictions.append(module["decode"](copy.deepcopy(row["x"]), slots))
        answers.append(predictions)
    return {"sites": sites, "answers": answers}


if __name__ == "__main__":
    req = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = invoke(runpy.run_path(sys.argv[1]), req)
    json.dump(result, sys.stdout, allow_nan=False)
