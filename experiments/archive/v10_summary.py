"""Validate the complete non-spectral V10 study and summarize paired effects."""
import argparse
import math
from pathlib import Path
from statistics import mean

import v8_summary as v8
from v8_summary import FACTOR, FROZEN, SCORES, SHAPES, read, write

NEW = tuple(range(201, 207))
BLOCKS = {
    "joint": (NEW, "pre start unsup semi shuffled"),
    "control": (NEW, "unsup semi"),
    "factor": (NEW, FACTOR + " feature basis"),
    "mu": (NEW, "unsup semi"),
    "local": (NEW, "semi"),
    "previous": (NEW, FACTOR + " unsup"),
}
QUARTETS = ("factor", "previous")
PROFILES = {b: (b, NEW) for b in ("joint", "control", "mu", "previous")}
PROFILES.update(joint_first=("joint", NEW[:3]), joint_extra=("joint", NEW[3:]))


def validate(key, rows, *, legacy_control=True):
    d, block, _, model = key
    p, n, _ = SHAPES[d]
    row = rows[0]
    decay, alpha, damping = (float(row[k]) for k in ("decay", "alpha", "damping"))
    supervised = model not in FROZEN and model != "unsup"
    expected_decay = {"Y": .7, "AR": .5}.get(d, .3)
    expected_damping = {"Y": 1, "O": 3, "C": .3}.get(d, .1)
    weight = 100 if d in ("C", "O") and (block != "control" or not legacy_control) else 10
    if (decay != expected_decay or damping != expected_damping
            or alpha != (weight if supervised else 0)):
        raise ValueError(f"Unexpected configuration for {key}")
    rank = math.ceil(min(n, p) * decay)
    if model != "basis":
        rank = math.ceil(rank * decay)
    config = dict(decay=decay, rank=rank, damping=damping, alpha=alpha)
    fit = v8.validate(key, rows, config=config, max_pre=25 if d == "Y" else 13,
                      max_steps=3)
    for k in ("head_acc", "head_macro", "majority", "coverage"):
        value = float(row[k])
        if not (0 <= value <= 1 if supervised else math.isnan(value)):
            raise ValueError(f"Invalid {k} in {key}")
    if model in FROZEN:
        if int(row["steps"]) or row["stop"] != "frozen":
            raise ValueError(f"Expected frozen representation for {key}")
    elif not (float(row["initial"]) > 0 and float(row["pre_cpu"]) + float(row["fit_cpu"]) > 0):
        raise ValueError(f"Invalid initial objective or CPU time for {key}")
    return fit


def load(folder, *, blocks=BLOCKS, validator=validate, peers=("previous", "mu", "local")):
    indices = blocks["joint"][0]
    expected = {f"{d}_{b}_{i:03}.csv" for d in SHAPES
                for b, (seeds, _) in blocks.items() for i in seeds}
    found = {p.name for p in folder.glob("*.csv")}
    if expected != found:
        raise ValueError(f"Missing or unexpected runs: {sorted(expected ^ found)}")

    # Check all individual starts as well as the means in replay(). Opposite
    # errors can cancel when two reports are compared only after averaging.
    starts = {}

    def check(key, rows):
        result = validator(key, rows)
        d, b, i, model = key
        if b in ("joint", "factor") and model == "semi":
            values = {int(r["repeat"]): tuple(float(r[k]) for k in SCORES) for r in rows}
            if starts.setdefault((d, i), values) != values:
                raise ValueError(f"Inconsistent replay of clustering starts for {key}")
        return result

    fits = v8.load(folder, blocks=blocks, validator=check)
    for d in SHAPES:
        for i in indices:
            for b, (_, models) in blocks.items():
                a = fits[d, b, i, "semi"]
                for name in models.split():
                    c = fits[d, b, i, name]
                    fields = ["decay", "damping", "pre_steps"]
                    if int(c["q"]):
                        fields.append("alpha")
                        control = fits[d, "control", i, "semi"]
                        if any(c[k] != control[k] for k in ("majority", "coverage")):
                            raise ValueError(f"Unpaired label diagnostics in {d} {b} {i} {name}")
                    if name.startswith("fixed_"):
                        fields.extend(["rank", "initial"])
                    if any(float(c[k]) != float(a[k]) for k in fields):
                        raise ValueError(f"Unmatched configuration or initial loss in {d} {b} {i} {name}")
            for other in peers:
                b = "joint"
                for m in blocks[other][1].split():
                    if m not in ("semi", "unsup"):
                        continue
                    a, c = (fits[d, col, i, m] for col in (b, other))
                    keys = ["pre_steps", "decay", "rank", "damping", "alpha", "initial"]
                    if any(a[k] != c[k] for k in keys):
                        raise ValueError(f"Different starting states in {d} {i} {b} {other}")
    replay(fits, indices)
    return fits


def table2(fits):
    return v8.table2(fits, PROFILES)


def replay(fits, seeds=NEW):
    rows = []
    keys = SCORES + ("initial", "loss", "reconstruction", "supervision", "head_acc", "head_macro",
                     "drift", "alpha", "decay", "rank", "damping", "pre_steps", "steps",
                     "step_sum", "chain_step_sum", "chain_gain")
    for d in SHAPES:
        for i in seeds:
            a, c = (fits[d, b, i, "semi"] for b in ("joint", "factor"))
            delta = max(abs(float(a[k]) - float(c[k])) for k in keys)
            if delta or a["stop"] != c["stop"]:
                raise ValueError(f"Different joint and factor replays for {d} {i}")
            rows.append(dict(dataset=d, seed=i, first="joint", repeat="factor", max_difference=delta))
    return rows


def comparisons(b, model):
    if b == "joint":
        yield b, "start"
        yield b, "pre"
        yield "mu", model
        yield "previous", model
    if b == "previous":
        yield "control", model
    if b == "joint":
        yield "control", model
        if model == "semi":
            yield "local", model
            yield b, "shuffled"
            yield b, "unsup"
    if b in QUARTETS and model == "semi":
        for name in FACTOR.split()[1:]:
            yield b, name
        if b == "factor":
            yield b, "feature"
            yield b, "basis"


def pair_rows(fits, contrasts=comparisons):
    pairs = []
    for (d, b, i, model), a in fits.items():
        if model not in ("semi", "unsup"):
            continue
        for ref, name in contrasts(b, model):
            c = fits[d, ref, i, name]
            head = drop = rec = ratio = ""
            if int(a["q"]) and int(c["q"]):
                head = float(a["head_acc"]) - float(c["head_acc"])
            if name not in FROZEN and name != "shuffled":
                # Costs remain comparable even when training weights differ.
                ratio = ((float(c["pre_cpu"]) + float(c["fit_cpu"])) /
                         (float(a["pre_cpu"]) + float(a["fit_cpu"])))
                if float(c["reconstruction"]) > 0:
                    rec = 1 - float(a["reconstruction"]) / float(c["reconstruction"])
                if float(a["alpha"]) == float(c["alpha"]) and float(c["loss"]) > 0:
                    drop = 1 - float(a["loss"]) / float(c["loss"])
            pairs.append(dict(dataset=d, block=b, seed=i, model=model, reference=ref, control=name,
                              **{k: a[k] - c[k] for k in SCORES}, head_acc=head,
                              relative_loss_drop=drop, reconstruction_drop=rec, cpu_ratio=ratio))
    return pairs


def factorial(fits):
    return v8.factorial(fits, {b: NEW for b in QUARTETS})


def held_rows(folder):
    return v8.held_rows(folder, NEW)


def hidden_comparison(folder, previous, seeds=NEW):
    """Match masks between complete solvers. Starts and weights may differ."""
    result = []
    for d in SHAPES:
        def collect(source):
            return {(int(r["seed"]), r["model"]): r for r in read(source/(d+".csv"))}
        new, old = collect(folder), collect(previous)
        for i in seeds:
            for model in FACTOR.split():
                a, b = new[i, model], old[i, model]
                fields = ("hidden", "observed_labels", "mean_fill_rmse")
                if any(a[k] != b[k] for k in fields):
                    raise ValueError(f"Unmatched hidden-entry trial for {d} {i} {model}")
                result.append(dict(dataset=d, seed=i, model=model,
                                   rmse=float(a["hidden_rmse"]), previous=float(b["hidden_rmse"]),
                                   improvement=float(b["hidden_rmse"])-float(a["hidden_rmse"])))
    return result


def sensitivity_rows(folder, fits):
    """Isolate one change at a time on matrices using the new settings."""
    rows = []
    for d, names in (("O", ["alpha10"]), ("C", ["alpha10", "uncontracted", "uncontracted_unsup"])):
        data = read(folder / (d + ".csv"))
        cases = {(int(r["seed"]), r["model"], int(r["repeat"])) for r in data}
        if len(cases) != len(data) or cases != {(i, m, t) for i in NEW for m in names for t in range(1, 11)}:
            raise ValueError(f"Missing or duplicate sensitivity trials in {d}")
        for i in NEW:
            for m in names:
                group = [r for r in data if int(r["seed"]) == i and r["model"] == m]
                weight = {"alpha10": 10, "uncontracted": 100, "uncontracted_unsup": 0}[m]
                for r in group:
                    if (r["dataset"] != d or float(r["alpha"]) != weight
                            or int(r["contract"]) != int(d == "C" and m == "alpha10")
                            or int(r["q"]) != (math.ceil(.1*SHAPES[d][1]) if weight else 0)
                            or not 0 <= float(r["loss"]) <= float(r["initial"]) < math.inf
                            or any(r[k] != group[0][k] for k in ("initial", "loss"))
                            or any(not 0 <= float(r[k]) <= 1 for k in SCORES)):
                        raise ValueError(f"Invalid sensitivity trial in {d} {i} {m}")
                ref = fits[d, "joint", i, "semi" if weight else "unsup"]
                scores = {k: mean(float(r[k]) for r in group) for k in SCORES}
                rows.append(dict(dataset=d, seed=i, control=m, **scores,
                                 **{"gain_"+k: ref[k]-scores[k] for k in SCORES}))
    return rows


def summarize(folder, out, held=None, control_held=None, timing=None, structure=None,
              sensitivity=None):
    fits = load(folder)
    scores, checks = table2(fits), replay(fits)
    reports = dict(fits=list(fits.values()), table2=scores, pairs=pair_rows(fits),
                   factorial=factorial(fits), replication=checks)
    if held is not None:
        reports["hidden"] = held_rows(held)
    if control_held is not None:
        if held is None:
            raise ValueError("--control-held requires --held")
        reports["hidden_control"] = held_rows(control_held)
        reports["hidden_cross"] = hidden_comparison(held, control_held)
    if timing is not None:
        from v10_time import timing_rows
        reports["timing"] = timing_rows(timing, fits)
    if structure is not None:
        from v10_structure import structure_rows
        reports["structure"] = structure_rows(structure, fits)
    if sensitivity is not None:
        reports["sensitivity"] = sensitivity_rows(sensitivity, fits)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        write(out / (name + ".csv"), rows)
    print(len(fits), "groups of ten starts")
    for profile in PROFILES:
        group = [r for r in scores if r["profile"] == profile]
        print(profile, sum(r["meets"] for r in group), "/", len(group), "by seed",
              sum(r["count"] for r in group), "/", sum(r["seeds"] for r in group))
    print("Max absolute replay difference", max(r["max_difference"] for r in checks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, default=Path("v10_results"))
    cli.add_argument("--held", type=Path, help="Optional v10_holdout CSV directory")
    cli.add_argument("--control-held", type=Path, help="V9 runs on the same masks")
    cli.add_argument("--timing", type=Path, help="Alternating full-cost timing trials")
    cli.add_argument("--structure", type=Path, help="CMUPIE branch and depth study")
    cli.add_argument("--sensitivity", type=Path, help="Weight and initialization controls")
    args = cli.parse_args()
    summarize(**vars(args))
