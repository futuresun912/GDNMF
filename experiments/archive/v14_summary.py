"""Audit V14 clustering, common steps, timing replays and two Yale studies."""
import argparse
from collections import defaultdict
from itertools import permutations
from math import isnan
from pathlib import Path
from statistics import mean, median

from v6_summary import SHAPES, METRICS, SCORES, read, write
import v8_summary as base
from v10_summary import pair_rows
from v11_summary import trajectory, validate
from v12_comparisons import FIGURE2
from v13_summary import inventory, effects

SEEDS = tuple(range(321, 327))
MODELS = dict(control="unsup semi", primary=base.FACTOR+" unsup shuffled parallel feature basis",
              sync=base.FACTOR, sync13=base.FACTOR, ordinary13=base.FACTOR,
              parallel14=base.FACTOR, sync_parallel=base.FACTOR)
QUARTETS = ("primary", "sync", "sync13", "ordinary13", "parallel14", "sync_parallel")
CLOCKS = ("v13", "joint", "lean")
FITS = dict(v13="control", joint="primary")
TIMES = ("pre_cpu", "fit_cpu", "pre_wall", "fit_wall")


def load(folder):
    files = {f"{d}_{b}_{i}.csv" for d in SHAPES for i in SEEDS for b in MODELS}
    inventory(folder, files)
    inventory(folder/"traces", files)
    fits = base.load(folder, blocks={b: (SEEDS, m) for b, m in MODELS.items()}, validator=validate)
    paths = {}
    for d in SHAPES:
        for i in SEEDS:
            for b, names in MODELS.items():
                group = defaultdict(list)
                for r in read(folder/"traces"/f"{d}_{b}_{i}.csv"):
                    if (r["dataset"], r["block"], int(r["seed"])) != (d, b, i):
                        raise ValueError("Inconsistent trace key")
                    group[r["model"]].append(r)
                if set(group) != set(names.split()):
                    raise ValueError(f"Incomplete traces for {d} {i} {b}")
                for m, rows in group.items():
                    key = d, b, i, m
                    fit = fits[key]
                    ref = fits[d, "control" if b in ("sync13", "ordinary13", "control") else "primary", i, "semi"]
                    fields = ["decay", "damping", "pre_steps"]
                    if m != "unsup":
                        fields += ["alpha", "majority", "coverage"]
                    if m in base.FACTOR.split() or m == "parallel":
                        fields += ["initial", "rank"]
                    if int(fit["steps"]) != 3 or any(fit[f] != ref[f] for f in fields):
                        raise ValueError(f"Unpaired fit for {key}")
                    paths[key] = trajectory(rows, fit, key)
            # V13 ordinary freezes are a separate replay of the control.
            a, z = (fits[d, b, i, "semi"] for b in ("control", "ordinary13"))
            if (any(a[k] != z[k] for k in a if k not in base.TIMES + ("block",))
                    or paths[d, "control", i, "semi"] != paths[d, "ordinary13", i, "semi"]):
                raise ValueError(f"Ordinary V13 replay mismatch in {d} {i}")
            # The preselected parallel control and its follow-up freezing
            # study must reproduce every clustering start and objective.
            a = fits[d, "primary", i, "parallel"]
            z = fits[d, "parallel14", i, "semi"]
            if (any(a[k] != z[k] for k in a if k not in base.TIMES + ("block", "model"))
                    or paths[d, "primary", i, "parallel"] != paths[d, "parallel14", i, "semi"]):
                raise ValueError(f"Parallel replay mismatch in {d} {i}")
            for b, v, m in (("control", "ordinary13", "semi"), ("primary", "parallel14", "parallel")):
                ref = [r for r in read(folder/f"{d}_{b}_{i}.csv") if r["model"] == m]
                trial = [r for r in read(folder/f"{d}_{v}_{i}.csv") if r["model"] == "semi"]
                if starts(ref) != starts(trial):
                    raise ValueError(f"Clustering replay mismatch in {d} {v} {i}")
    return fits, paths


def schedules(paths):
    for d in SHAPES:
        for i in SEEDS:
            for b, normal in (("sync13", "control"), ("sync", "primary"), ("sync_parallel", "parallel14")):
                p = paths[d, b, i, "semi"]
                q = paths[d, normal, i, "semi"]
                if (any(paths[d, b, i, m] != p for m in base.FACTOR.split())
                        or len(p) != 3 or any(x > y for x, y in zip(p, q))):
                    raise ValueError(f"Unequal or larger synchronized step for {d} {b} {i}")
                yield dict(dataset=d, seed=i, block=b, reduced=int(p != q),
                           step1=p[0], step2=p[1], step3=p[2],
                           original_sum=sum(q), synchronized_sum=sum(p))


def comparisons(b, m):
    if b == "primary":
        yield "control", m
        if m == "semi":
            for name in ("parallel", "shuffled", "unsup", "basis", "feature"):
                yield b, name
    if b in QUARTETS and m == "semi":
        for name in base.FACTOR.split()[1:]:
            yield b, name
        if b == "sync":
            yield "sync13", "semi"


def architecture(fits):
    for d in SHAPES:
        for k in METRICS:
            scores = {m: mean(fits[d, "primary", i, m][k] for i in SEEDS)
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


def starts(group):
    """Require all ten starts, fixed metadata and finite, ordered scores."""
    ordered = sorted(group, key=lambda r: int(r["repeat"]))
    if [int(r["repeat"]) for r in ordered] != list(range(1, 11)):
        raise ValueError("Missing or repeated k-means start")
    ref = ordered[0]
    fields = set(ref)-set(SCORES)-{"repeat"}
    if (any(r[k] != ref[k] for k in fields for r in ordered)
            or any(not 0 <= float(r[k]) <= 1 for r in ordered for k in SCORES)
            or any(float(r[p+"acc"]) > float(r[p+"purity"])+1e-10
                   for r in ordered for p in ("", "free_"))):
        raise ValueError("Inconsistent starts")
    return [tuple(float(r[k]) for k in SCORES) for r in ordered]


def average(group):
    scores = starts(group)
    ref = group[0]
    if (not 0 <= float(ref["loss"]) <= float(ref["initial"]) < float("inf")
            or int(ref["predicted"]) not in (0, 1)):
        raise ValueError("Invalid objective or prediction flag")
    return dict(initial=ref["initial"], loss=ref["loss"], predicted=int(ref["predicted"]),
                **{k: mean(x) for k, x in zip(SCORES, zip(*scores))})


def yale(folder, followup=False):
    inventory(folder, {"Y.csv"})
    profiles = ("v13", "square", "contrast") if followup else ("v13", "matched", "parallel", "joint")
    seeds = range(401, 441) if followup else range(341, 381)
    groups = defaultdict(list)
    for r in read(folder/"Y.csv"):
        groups[int(r["seed"]), r["profile"]].append(r)
    if groups.keys() != {(i, p) for i in seeds for p in profiles}:
        raise ValueError("Unpaired Yale masks")
    for i in seeds:
        first = groups[i, "v13"][0]
        for p in profiles:
            rows = groups[i, p]
            ref = rows[0]
            info = average(rows)
            if (not 0 < int(ref["seen"]) <= 15 or ref["seen"] != first["seen"]
                    or int(ref["q"]) != 17 or (p in ("v13", "parallel") and info["predicted"])):
                raise ValueError("Yale label coverage or prediction mismatch")
            if followup:
                info["cpu"] = float(ref["cpu"])
                if not 0 < info["cpu"] < float("inf"):
                    raise ValueError("Invalid CPU time")
            elif p in ("matched", "joint"):
                source = "v13" if p == "matched" else "parallel"
                if info["initial"] != groups[i, source][0]["initial"]:
                    raise ValueError("Mismatched Yale initialization")
            yield dict(seed=i, profile=p, seen=int(ref["seen"]), **info)


def clock_rows(d, data, folder, fits):
    groups = defaultdict(list)
    for r in data:
        groups[int(r["seed"]), r["profile"], r["model"]].append(r)
    expected = {(i, p, m) for i in SEEDS for p in CLOCKS for m in ("semi", "unsup")}
    expected.update((i, "matched", "semi") for i in SEEDS)
    if groups.keys() != expected:
        raise ValueError(f"Missing timing fit for {d}")
    orders = set()
    for i in SEEDS:
        references = {p: read(folder/f"{d}_{b}_{i}.csv") for p, b in FITS.items()}
        orders.add(tuple(int(groups[i, p, "semi"][0]["position"]) for p in CLOCKS))
        for m in ("unsup", "semi"):
            for p in (CLOCKS if m == "unsup" else CLOCKS+("matched",)):
                group = groups[i, p, m]
                info = average(group)
                r = group[0]
                time = {k: float(r[k]) for k in TIMES}
                if (r["dataset"] != d or int(r["steps"]) != 3
                        or ((m == "unsup" or p == "v13") and info["predicted"])):
                    raise ValueError("Invalid timing metadata")
                if p == "matched":
                    if (not all(isnan(t) for t in time.values()) or int(r["position"]) != 0
                            or r["initial"] != fits[d, "control", i, m]["initial"]):
                        raise ValueError("Matched profile must reuse the V13 start without clocks")
                elif (any(not 0 < t < float("inf") for t in time.values())
                      or any(r[k] != groups[i, p, "semi"][0][k]
                             for k in ("position", "pre_cpu", "pre_wall"))):
                    raise ValueError("Invalid or unpaired clocks")
                if p in FITS:
                    ref = fits[d, FITS[p], i, m]
                    original = [a for a in references[p] if a["model"] == m]
                    if (starts(group) != starts(original)
                            or any(info[k] != ref[k] for k in ("initial", "loss"))):
                        raise ValueError(f"Timing replay differs from main run {d} {i} {m} {p}")
                yield dict(dataset=d, seed=i, model=m, profile=p, **info, **time)
    if orders != set(permutations((1, 2, 3))):
        raise ValueError(f"Unbalanced training order in {d}")


def timing(rows):
    index = {(r["dataset"], r["seed"], r["model"], r["profile"]): r for r in rows}
    pairs = []
    for d in SHAPES:
        for i in SEEDS:
            for m in ("unsup", "semi"):
                times = {}
                for p in CLOCKS:
                    row = index[d, i, m, p]
                    for unit in ("cpu", "wall"):
                        times[p+"_"+unit] = row["pre_"+unit]+row["fit_"+unit]
                    times[p+"_fit"] = row["fit_cpu"]
                    times[p+"_pre"] = row["pre_cpu"]
                for p in ("joint", "lean"):
                    for unit in ("cpu", "wall", "fit", "pre"):
                        times[p+"_speed_"+unit] = times["v13_"+unit]/times[p+"_"+unit]
                pairs.append(dict(dataset=d, seed=i, model=m, **times))
    summary = []
    for d in (*SHAPES, "all"):
        for m in ("unsup", "semi", "all"):
            group = [r for r in pairs if (d == "all" or r["dataset"] == d)
                     and (m == "all" or r["model"] == m)]
            values = {k: median(r[k] for r in group) for k in group[0] if k not in ("dataset", "seed", "model")}
            wins = {p+"_wins": sum(r[p+"_speed_cpu"] > 1 for r in group) for p in ("joint", "lean")}
            summary.append(dict(dataset=d, model=m, pairs=len(group), **wins, **values))
    return pairs, summary


def parallel_clocks(folder, fits):
    inventory(folder, {d+".csv" for d in SHAPES})
    records = []
    for d in SHAPES:
        actual = read(folder/(d+".csv"))
        rows = {(int(r["seed"]), r["model"], r["profile"]): r for r in actual}
        expected = {(i, m, v) for i in SEEDS for m in ("unsup", "semi") for v in ("v13", "parallel")}
        if rows.keys() != expected or len(actual) != len(expected):
            raise ValueError(f"Incomplete follow-up timing in {d}")
        for i in SEEDS:
            for m in ("unsup", "semi"):
                time = {}
                for v in ("v13", "parallel"):
                    r = rows[i, m, v]
                    b = "control" if v == "v13" else "primary"
                    ref = fits[d, b, i, "parallel" if v == "parallel" and m == "semi" else m]
                    pos = 1 if (i % 2 == 1) == (v == "v13") else 2
                    if (r["dataset"] != d or int(r["position"]) != pos
                            or any(r[k] != ref[k] for k in ("initial", "loss"))
                            or any(not 0 < float(r[k]) < float("inf") for k in TIMES)
                            or any(r[k] != rows[i, "semi", v][k] for k in ("pre_cpu", "pre_wall"))):
                        raise ValueError(f"Inconsistent follow-up timing in {d} {i} {m}")
                    for unit in ("cpu", "wall"):
                        time[v+"_"+unit] = float(r["pre_"+unit])+float(r["fit_"+unit])
                for unit in ("cpu", "wall"):
                    time["speed_"+unit] = time["v13_"+unit]/time["parallel_"+unit]
                records.append(dict(dataset=d, seed=i, model=m, **time))
    return records


def confirmation_rows(folder):
    seeds = tuple(range(451, 454))
    blocks = {"control": (seeds, "unsup semi"), "primary": (seeds, "unsup semi parallel")}
    files = {f"{d}_{b}_{i}.csv" for d in SHAPES for b in blocks for i in seeds}
    inventory(folder, files)
    inventory(folder/"traces", files)
    fits = base.load(folder, blocks=blocks, validator=validate)
    for d in SHAPES:
        for i in seeds:
            for b, (_, models) in blocks.items():
                records = read(folder/"traces"/f"{d}_{b}_{i}.csv")
                if (set(r["model"] for r in records) != set(models.split())
                        or any((r["dataset"], r["block"], int(r["seed"])) != (d, b, i) for r in records)):
                    raise ValueError("Invalid additional trace")
                for m in models.split():
                    key = d, b, i, m
                    path = trajectory([r for r in records if r["model"] == m], fits[key], key)
                    if len(path) != 3:
                        raise ValueError("Unexpected confirmation budget")
            a, z = (fits[d, "primary", i, m] for m in ("parallel", "semi"))
            if any(a[k] != z[k] for k in ("initial", "coverage", "pre_steps", "majority")):
                raise ValueError("Unpaired confirmation control")
    view = dict(fits)
    for d in SHAPES:
        for i in seeds:
            view[d, "parallel", i, "unsup"] = fits[d, "primary", i, "unsup"]
            view[d, "parallel", i, "semi"] = fits[d, "primary", i, "parallel"]
    return list(fits.values()), base.table2(view, {p: (b, seeds) for p, b in
                                                   dict(FITS, parallel="parallel").items()})


def summarize(folder, out, held=None, clocks=None, stability=None, contrast=None,
              parallel=None, confirmation=None):
    fits, paths = load(folder)
    rows = base.factorial(fits, {b: SEEDS for b in QUARTETS})
    tables = dict(fits=list(fits.values()), pairs=pair_rows(fits, comparisons),
                  factorial=rows, effects=list(effects(rows, QUARTETS)),
                  schedules=list(schedules(paths)), figure2=list(architecture(fits)))
    lookup = dict(fits)
    profiles = {p: (b, SEEDS) for p, b in FITS.items()}
    for d in SHAPES:
        for i in SEEDS:
            lookup[d, "parallel", i, "unsup"] = fits[d, "primary", i, "unsup"]
            lookup[d, "parallel", i, "semi"] = fits[d, "primary", i, "parallel"]
    profiles["parallel"] = ("parallel", SEEDS)
    if held is not None:
        tables["hidden"] = hidden(held)
    if confirmation is not None:
        tables["confirmation"], tables["extra_table2"] = confirmation_rows(confirmation)
    if parallel is not None:
        tables["parallel_timing"] = parallel_clocks(parallel, fits)
    if clocks is not None:
        inventory(clocks, {d+".csv" for d in SHAPES})
        recorded = [r for d in SHAPES for r in clock_rows(d, read(clocks/(d+".csv")), folder, fits)]
        tables["replay"] = recorded
        tables["timed_pairs"], tables["timing"] = timing(recorded)
        for r in recorded:
            lookup[r["dataset"], r["profile"], r["seed"], r["model"]] = r
        for d in SHAPES:
            for i in SEEDS:
                # The matched configuration uses V13 pretraining. Neither
                # supervised-only change can affect the unsupervised fit.
                lookup[d, "matched", i, "unsup"] = fits[d, "control", i, "unsup"]
        profiles.update(matched=("matched", SEEDS), lean=("lean", SEEDS))
    tables["table2"] = base.table2(lookup, profiles)
    for name, location in (("stability", stability), ("contrast", contrast)):
        if location is not None:
            tables[name] = list(yale(location, name == "contrast"))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        write(out/(name+".csv"), data)
    for p in profiles:
        group = [r for r in tables["table2"] if r["profile"] == p]
        print(p, sum(r["meets"] for r in group), "/ 30 means,",
              sum(r["count"] for r in group), "/ 180 per mask")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    for option in ("held", "clocks", "stability", "contrast", "parallel", "confirmation"):
        parser.add_argument("--"+option, type=Path)
    summarize(**vars(parser.parse_args()))
