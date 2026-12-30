"""Audit paired V13 trajectories, clustering starts, frozen factors and costs."""
import argparse
from collections import defaultdict
from itertools import permutations
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import v8_summary as base
from v6_summary import SHAPES, METRICS, SCORES, read, write
from v10_summary import pair_rows
from v11_summary import trajectory, validate
from v12_comparisons import FIGURE2

SEEDS = tuple(range(281, 287))
MODELS = {"control": "unsup semi code", "primary": "unsup semi shuffled plain",
          "factor": base.FACTOR + " feature basis", "sync": base.FACTOR, "sync12": base.FACTOR}
QUARTETS = ("factor", "sync", "sync12")
BLOCKS = {k: (SEEDS, names) for k, names in MODELS.items()}
VERSIONS = {"v12": ("control", "semi"), "code": ("control", "code"),
            "v13": ("primary", "semi"), "plain": ("primary", "plain")}


def inventory(folder, names):
    found = {p.name for p in folder.glob("*.csv")}
    if found != names:
        raise ValueError(f"Missing or unexpected files in {folder}: {sorted(found ^ names)}")


def load(folder):
    files = {f"{d}_{b}_{i}.csv" for d in SHAPES for b in BLOCKS for i in SEEDS}
    inventory(folder, files)
    inventory(folder/"traces", files)
    starts = {}

    def check(key, rows):
        fit = validate(key, rows)
        d, b, i, model = key
        if int(fit["steps"]) != 3:
            raise ValueError(f"Unexpected training budget for {key}")
        if b in ("primary", "factor") and model == "semi":
            scores = {int(r["repeat"]): tuple(float(r[k]) for k in SCORES) for r in rows}
            if starts.setdefault((d, i), scores) != scores:
                raise ValueError(f"Full model did not reproduce all starts for {key}")
        return fit

    fits = base.load(folder, blocks=BLOCKS, validator=check)
    paths = {}
    for d in SHAPES:
        for i in SEEDS:
            ref = fits[d, "primary", i, "semi"]
            for b, names in MODELS.items():
                groups = defaultdict(list)
                for row in read(folder/"traces"/f"{d}_{b}_{i}.csv"):
                    if (row["dataset"], row["block"], int(row["seed"])) != (d, b, i):
                        raise ValueError("Trace metadata does not match the file")
                    groups[row["model"]].append(row)
                if set(groups) != set(names.split()):
                    raise ValueError(f"Incomplete traces for {d} {i} {b}")
                for m, rows in groups.items():
                    key = d, b, i, m
                    fit = fits[key]
                    fields = ["pre_steps", "damping", "decay"]
                    if m != "unsup":
                        fields += ["alpha", "coverage", "majority"]
                    if m not in ("feature", "basis", "shuffled"):
                        other = fits[d, "primary", i, "unsup"] if m == "unsup" else ref
                        if fit["initial"] != other["initial"]:
                            raise ValueError(f"Initial loss mismatch for {key}")
                    if any(fit[k] != ref[k] for k in fields):
                        raise ValueError(f"Unpaired model for {key}")
                    paths[key] = trajectory(rows, fit, key)
            other = fits[d, "factor", i, "semi"]
            if any(ref[k] != other[k] for k in ref if k not in base.TIMES + ("block",)):
                raise ValueError(f"Full model fit mismatch for {d} {i}")
            if paths[d, "primary", i, "semi"] != paths[d, "factor", i, "semi"]:
                raise ValueError(f"Full model step mismatch for {d} {i}")
    return fits, paths


def schedules(paths):
    for d in SHAPES:
        for i in SEEDS:
            for b, (ordinary, model) in (("sync12", ("control", "code")), ("sync", ("primary", "semi"))):
                path = paths[d, b, i, "semi"]
                full = paths[d, ordinary, i, model]
                if (any(paths[d, b, i, m] != path for m in base.FACTOR.split())
                        or any(x > y for x, y in zip(path, full))):
                    raise ValueError(f"Invalid synchronized path for {d} {b} {i}")
                yield dict(dataset=d, seed=i, block=b, reduced=int(path != full),
                           step1=path[0], step2=path[1], step3=path[2],
                           original_sum=sum(full), synchronized_sum=sum(path))


def targets(fits):
    # Each variant shares the unsupervised run of its own solver version.
    view = {}
    for label, (b, m) in VERSIONS.items():
        for d in SHAPES:
            for i in SEEDS:
                view[d, label, i, "semi"] = fits[d, b, i, m]
                view[d, label, i, "unsup"] = fits[d, b, i, "unsup"]
    return base.table2(view, {name: (name, SEEDS) for name in VERSIONS})


def comparisons(b, m):
    if b == "primary":
        yield "control", m
        if m == "semi":
            yield "control", "code"
            for name in ("plain", "shuffled", "unsup"):
                yield b, name
    if b in QUARTETS and m == "semi":
        for name in MODELS[b].split()[1:]:
            yield b, name
        if b == "sync":
            yield "sync12", "semi"


def effects(rows, blocks=None):
    for b in (QUARTETS if blocks is None else blocks):
        for metric in SCORES + ("head_acc", "loss_reduction"):
            for d in (*SHAPES, "all"):
                group = [r for r in rows if r["block"] == b and r["metric"] == metric
                         and (d == "all" or d == r["dataset"])]
                gaps = [r["full"]-max(r["left_only"], r["right_only"]) for r in group]
                yield dict(block=b, dataset=d, metric=metric, trials=len(group),
                           wins=sum(r["beats_both_singles"] for r in group),
                           margin=mean(gaps), margin_sd=stdev(gaps),
                           **{k: mean(r[k] for r in group) for k in
                              ("full", "left_only", "right_only", "neither",
                               "add_left", "add_right", "both_minus_neither", "interaction")})


def architecture(fits):
    for d in SHAPES:
        for k in METRICS:
            scores = {m: mean(fits[d, "factor", i, m][k] for i in SEEDS)
                      for m in ("semi", "basis", "feature")}
            gap = scores["semi"]-max(scores["basis"], scores["feature"])
            yield dict(dataset=d, metric=k, plotted=int(d in FIGURE2 and k != "acc"),
                       **scores, margin=gap, above_both=int(gap > 1e-12))


def hidden(folder):
    inventory(folder, {d+".csv" for d in SHAPES})
    rows = base.held_rows(folder, SEEDS)
    for d in SHAPES:
        paths = {}
        for r in read(folder/(d+".csv")):
            path = tuple(float(r[f"step{t}"]) for t in (1, 2, 3))
            if any(not 0 < s <= 1 for s in path) or paths.setdefault(r["seed"], path) != path:
                raise ValueError(f"Unequal masked steps for {d}")
    return rows


def timed_dataset(d, data, fits):
    profiles = ("v12", "direct", "v13")
    rows = {(int(r["seed"]), r["model"], r["profile"]): r for r in data}
    expected = {(i, m, v) for i in SEEDS for m in ("unsup", "semi") for v in profiles}
    if len(rows) != len(data) or rows.keys() != expected:
        raise ValueError(f"Missing or duplicate timing row in {d}")
    orders = set()
    result = []
    for i in SEEDS:
        pos = tuple(int(rows[i, "semi", v]["position"]) for v in profiles)
        orders.add(pos)
        for m in ("unsup", "semi"):
            cost = {}
            for v in profiles:
                r = rows[i, m, v]
                other = rows[i, "semi", v]
                ref = fits[d, "control" if v == "v12" else "primary", i, m]
                if (r["dataset"] != d or int(r["steps"]) != 3 or r["initial"] != ref["initial"]
                        or (v != "direct" and r["loss"] != ref["loss"])
                        or not 0 <= float(r["loss"]) <= float(r["initial"])
                        or any(r[k] != other[k] for k in ("pre_cpu", "pre_wall", "position"))):
                    raise ValueError(f"Unpaired timing run in {d} {i} {v} {m}")
                for unit in ("cpu", "wall"):
                    a, b = (float(r[p+"_"+unit]) for p in ("pre", "fit"))
                    if not (0 < a < float("inf") and 0 < b < float("inf")):
                        raise ValueError("Invalid timing")
                    cost[v+"_"+unit] = a+b
                    if unit == "cpu":
                        cost[v+"_fit"] = b
                        cost[v+"_pre"] = a
            for name in ("relative_code_error", "relative_loss_error"):
                errors = {float(rows[i, m, v][name]) for v in profiles}
                error = errors.pop()
                if errors or not isfinite(error) or error < 0:
                    raise ValueError("Invalid relative difference")
                cost[name] = error
            a, b = (float(rows[i, m, v]["loss"]) for v in ("direct", "v13"))
            if abs(cost["relative_loss_error"] - abs(a-b)/max(a, 2.22e-16)) > 5e-10:
                raise ValueError("Inconsistent direct loss")
            for k in ("cpu", "wall", "fit", "pre"):
                for v in ("v12", "direct"):
                    cost[v+"_to_v13_"+k] = cost[v+"_"+k]/cost["v13_"+k]
            result.append(dict(dataset=d, seed=i, model=m, **cost))
    if orders != set(permutations((1, 2, 3))):
        raise ValueError(f"Unbalanced execution order in {d}")
    return result


def timing(folder, fits):
    inventory(folder, {d+".csv" for d in SHAPES})
    rows = [x for d in SHAPES for x in timed_dataset(d, read(folder/(d+".csv")), fits)]
    summary = []
    for d in (*SHAPES, "all"):
        for m in ("unsup", "semi", "all"):
            subset = [r for r in rows if (r["dataset"] == d or d == "all")
                      and (r["model"] == m or m == "all")]
            values = {k: (max if k.startswith("relative_") else median)(r[k] for r in subset)
                      for k in rows[0] if k not in ("dataset", "seed", "model")}
            summary.append(dict(dataset=d, model=m, pairs=len(subset),
                                wins=sum(r["v12_to_v13_cpu"] > 1 for r in subset), **values))
    return rows, summary


def restart_rows(folder, fits):
    inventory(folder, {"Y.csv"})
    groups = defaultdict(list)
    for row in read(folder/"Y.csv"):
        groups[int(row["seed"]), row["model"]].append(row)
    seeds = SEEDS + tuple(range(301, 313))
    if groups.keys() != {(i, m) for i in seeds for m in ("single", "triple")}:
        raise ValueError("Incomplete or extra Yale masks")
    for i in seeds:
        result = dict(seed=i, phase="exploratory" if i in SEEDS else "additional")
        anchor = groups[i, "single"][0]
        for m, count in (("single", 1), ("triple", 3)):
            group = sorted(groups[i, m], key=lambda r: int(r["repeat"]))
            if [int(r["repeat"]) for r in group] != list(range(1, 11)):
                raise ValueError("Duplicate or missing Yale clustering starts")
            ref = group[0]
            if (any(r[k] != ref[k] for r in group for k in ref if k not in SCORES + ("repeat",))
                    or any(ref[k] != anchor[k] for k in ("q", "classes_seen", "loss1"))
                    or int(ref["q"]) != 17 or not 0 < int(ref["classes_seen"]) <= 15):
                raise ValueError("Mismatched Yale initialization or supervision")
            for j in range(1, count+1):
                if int(ref[f"start{j}"]) != 161000+i+1000003*(j-1):
                    raise ValueError("Unexpected restart seed")
            losses = [float(ref[f"loss{j}"]) for j in range(1, count+1)]
            winner = int(ref["selected"])
            if (not 1 <= winner <= count or not all(0 <= x < float("inf") for x in losses)
                    or losses[winner-1] != min(losses) or float(ref["loss"]) != min(losses)):
                raise ValueError("Restart did not select minimum training loss")
            if any(not 0 < float(ref[k]) < float("inf") for k in ("cpu", "wall")):
                raise ValueError("Invalid restart clocks")
            if any(not 0 <= float(r[k]) <= 1 for r in group for k in SCORES):
                raise ValueError("Invalid restart score")
            result.update({m+"_"+k: mean(float(r[k]) for r in group) for k in SCORES})
            result.update({m+"_"+k: float(ref[k]) for k in ("cpu", "wall", "loss")})
            if m == "single" and i in SEEDS:
                main = fits["Y", "primary", i, "semi"]
                if ref["loss"] != main["loss"] or any(result[m+"_"+k] != main[k] for k in SCORES):
                    raise ValueError("Yale reference differs from primary study")
        if winner == 1 and any(result["single_"+k] != result["triple_"+k] for k in SCORES):
            raise ValueError("Changed scores with identical selected initialization")
        yield dict(**result, selected=winner, seen=int(anchor["classes_seen"]),
                   delta_acc=result["triple_acc"]-result["single_acc"])


def horizon(folder, main_folder, main):
    """Verify the three-sweep prefix of every six-sweep synchronized run."""
    blocks = {"sync": BLOCKS["sync"], "ordinary": (SEEDS, "semi")}
    files = {f"{d}_{b}_{i}.csv" for d in SHAPES for i in SEEDS for b in blocks}
    inventory(folder, files)
    inventory(folder/"traces", files)

    def verify(key, rows):
        d, b, i, m = key
        ref = main[d, "primary" if b == "ordinary" else b, i, m]
        cfg = {k: float(ref[k]) for k in ("alpha", "rank", "damping", "decay")}
        fit = base.validate(key, rows, config=cfg, max_pre=25, max_steps=6)
        if int(fit["steps"]) != 6 or any(fit[k] != ref[k] for k in
                                         ("initial", "pre_steps", "majority", "coverage")):
            raise ValueError(f"Unpaired extended run {key}")
        return fit

    fits = base.load(folder, blocks=blocks, validator=verify)
    for file in sorted(files):
        ordinary = "_ordinary_" in file
        first = read(main_folder/"traces"/file.replace("_ordinary_", "_primary_"))
        if ordinary:
            first = [dict(r, block="ordinary") for r in first if r["model"] == "semi"]
        block = "ordinary" if ordinary else "sync"
        last = read(folder/"traces"/file)
        expected = sorted(first, key=lambda r: (r["model"], r["iteration"]))
        actual = sorted((r for r in last if int(r["iteration"]) <= 3),
                        key=lambda r: (r["model"], r["iteration"]))
        if expected != actual or len(last) != (6 if ordinary else 24):
            raise ValueError(f"Changed prefix in {file}")
        paths = set()
        for m in blocks[block][1].split():
            group = [r for r in last if r["model"] == m]
            key = first[0]["dataset"], block, int(first[0]["seed"]), m
            if any((r["dataset"], r["block"], int(r["seed"])) != key[:3] for r in group):
                raise ValueError("Incorrect extended trace key")
            paths.add(trajectory(group, fits[key], key))
        if len(paths) != 1:
            raise ValueError(f"Unequal six-sweep steps in {file}")
    rows = base.factorial(fits, {"sync": SEEDS})
    for row in rows:
        row["block"] = "six"
    return list(fits.values()), rows, list(effects(rows, ("six",)))


def summarize(folder, out, held=None, clocks=None, restarts=None, extended=None):
    fits, paths = load(folder)
    rows = base.factorial(fits, {b: SEEDS for b in QUARTETS})
    tables = dict(fits=list(fits.values()), table2=targets(fits),
                  pairs=pair_rows(fits, comparisons), factorial=rows, effects=list(effects(rows)),
                  schedules=list(schedules(paths)), figure2=list(architecture(fits)))
    if held is not None:
        tables["hidden"] = hidden(held)
    if extended is not None:
        tables["extended"], tables["six_pairs"], tables["six_effects"] = horizon(extended, folder, fits)
    if restarts is not None:
        tables["restarts"] = list(restart_rows(restarts, fits))
    if clocks is not None:
        tables["timed_pairs"], tables["timing"] = timing(clocks, fits)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        write(out/(name+".csv"), data)
    for profile in VERSIONS:
        subset = [r for r in tables["table2"] if r["profile"] == profile]
        print(profile, sum(x["meets"] for x in subset), "/ 30 means,",
              sum(x["count"] for x in subset), "/ 180 per mask")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--held", type=Path)
    parser.add_argument("--clocks", type=Path)
    parser.add_argument("--restarts", type=Path)
    parser.add_argument("--extended", type=Path)
    summarize(**vars(parser.parse_args()))
