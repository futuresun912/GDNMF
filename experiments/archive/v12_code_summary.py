"""Audits for the H-only transport option. Compare all six training orders."""
from collections import defaultdict
from itertools import permutations
import math

import v8_summary as base
from v6_summary import SHAPES, SCORES, read
from v11_summary import trajectory, validate
from v12_comparisons import figure2_rows


def timing_rows(folder, fits, seeds):
    keys = {"v11": ("control", "semi"), "joint": ("joint", "semi"), "code": ("joint", "code")}
    result = []
    for d in SHAPES:
        data = read(folder / (d + ".csv"))
        rows = {(int(r["seed"]), r["profile"]): r for r in data}
        if len(rows) != len(data) or rows.keys() != {(i, p) for i in seeds for p in keys}:
            raise ValueError(f"Missing three-way timing rows for {d}")
        orders = set()
        for i in seeds:
            positions = []
            for p, (block, model) in keys.items():
                fit = fits[d, block, i, model]
                row = rows[i, p]
                positions.append(int(row["position"]))
                if (d != row["dataset"] or any(row[f] != fit[f] for f in ("initial", "loss"))
                        or any(not 0 < float(row[f]) < math.inf for f in ("cpu", "wall"))):
                    raise ValueError(f"Unpaired timed loss or invalid clock in {d} {i} {p}")
            orders.add(tuple(positions))
        if orders != set(permutations((1, 2, 3))):
            raise ValueError(f"Unbalanced training orders for {d}")
        for i in seeds:
            pairs = {p: float(rows[i, p]["cpu"]) for p in keys}
            result.append(dict(dataset=d, seed=i, **pairs,
                               v11_to_code=pairs["v11"]/pairs["code"],
                               v11_to_joint=pairs["v11"]/pairs["joint"],
                               joint_to_code=pairs["joint"]/pairs["code"]))
    return result


def check(folder, fits, seeds):
    models = {"factor": base.FACTOR+" feature basis", "sync": base.FACTOR}
    blocks = {b: (seeds, m) for b, m in models.items()}
    values = base.load(folder, blocks=blocks, validator=validate)
    panels = dict(values)
    for d in SHAPES:
        for i in seeds:
            ref = fits[d, "joint", i, "code"]
            full = values[d, "factor", i, "semi"]
            if any(ref[k] != full[k] for k in SCORES+("initial", "loss", "head_acc", "drift")):
                raise ValueError(f"H-only transport replay failed in {d} {i}")
            for model in ("basis", "feature", "semi"):
                panels[d, "control", i, model] = fits[d, "control", i, model]
            for b in models:
                rows = defaultdict(list)
                for r in read(folder/"traces"/f"{d}_{b}_{i}.csv"):
                    if (r["dataset"], r["block"], int(r["seed"])) != (d, b, i):
                        raise ValueError(f"Wrong H-only trace {d} {b} {i}")
                    rows[r["model"]].append(r)
                if rows.keys() != set(models[b].split()):
                    raise ValueError(f"Incomplete H-only trace {d} {b} {i}")
                paths = set()
                for m, group in rows.items():
                    fit = values[d, b, i, m]
                    if (int(fit["steps"]) != 3 or fit["coverage"] != ref["coverage"]
                            or (m in base.FACTOR.split() and fit["initial"] != ref["initial"])):
                        raise ValueError(f"Mismatched H-only fit {d} {b} {i} {m}")
                    paths.add(trajectory(group, fit, (d, b, i, m)))
                if b == "sync" and len(paths) != 1:
                    raise ValueError(f"Unequal H-only steps for {d} {i}")
    return {"code_timing": timing_rows(folder, fits, seeds),
            "code_factorial": base.factorial(values, {b: seeds for b in models}),
            "code_figure2": [r for r in figure2_rows(panels, seeds) if r["version"] == 12]}
