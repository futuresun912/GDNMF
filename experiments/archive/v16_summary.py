"""Validate every start and step of the paired V15/V16 experiment."""
import argparse
from collections import defaultdict
from math import isclose
from random import Random
from pathlib import Path
from statistics import mean, median, stdev

from v6_summary import SHAPES, METRICS, SCORES, write, read
from v8_summary import FACTOR, factorial, table2, TIMES
from v12_comparisons import FIGURE2
from v13_summary import effects, inventory
from v14_summary import starts
from v15_summary import load

SEEDS = tuple(range(601, 607))
PROFILES = {"v15": ("ref15", "sync"), "v16": ("full16", "sync16")}
BLOCKS = {key: models for a, b in PROFILES.values()
          for key, models in [(a, "unsup semi basis feature"), (b, FACTOR)]}


def comparable(rows, model, *, replay=False):
    """Compare all starts, not only their means. Profile names and clocks differ."""
    return {int(r["repeat"]): {k: v for k, v in r.items()
                               if k not in TIMES and k != "block" and not (replay and k == "stop")}
            for r in rows if r["model"] == model}


def schedules(folder, fits, paths, *, profiles=PROFILES, seeds=None):
    if seeds is None:
        seeds = SEEDS
    a, b = (regular for regular, _ in profiles.values())
    for d in SHAPES:
        for i in seeds:
            raw = {b: read(folder/f"{d}_{b}_{i}.csv") for pair in profiles.values() for b in pair}
            if (comparable(raw[a], "unsup") != comparable(raw[b], "unsup")
                    or paths[d, a, i, "unsup"] != paths[d, b, i, "unsup"]):
                raise ValueError(f"Label-free regression in {d} {i}")
            for m in ("basis", "feature"):
                if fits[d, a, i, m]["initial"] != fits[d, b, i, m]["initial"]:
                    raise ValueError(f"Different starting factors in {d} {i} {m}")
            for label, (regular, sync) in profiles.items():
                common = paths[d, sync, i, "semi"]
                original = paths[d, regular, i, "semi"]
                if (any(paths[d, sync, i, m] != common for m in FACTOR.split())
                        or any(x > y for x, y in zip(common, original))):
                    raise ValueError(f"Unequal steps within {sync} {d} {i}")
                # A shorter accepted path cannot be counted as an identical replay.
                # Ordinary tolerance may be reached exactly on the last
                # sweep, even though the scheduled replay runs to its limit.
                if (common == original and comparable(raw[regular], "semi", replay=True)
                        != comparable(raw[sync], "semi", replay=True)):
                    raise ValueError(f"Replay mismatch in {d} {i} {label}")
                yield dict(dataset=d, seed=i, profile=label,
                           step1=common[0], step2=common[1], step3=common[2],
                           same_path=int(original == common), original_length=sum(original),
                           common_length=sum(common))


def architecture(fits, *, profiles=PROFILES, seeds=None):
    if seeds is None:
        seeds = SEEDS
    for label, (b, _) in profiles.items():
        for d in SHAPES:
            for k in METRICS:
                data = [[fits[d, b, i, m][k] for i in seeds] for m in ("semi", "basis", "feature")]
                a, x, y = map(mean, data)
                yield dict(profile=label, dataset=d, metric=k, full=a, basis=x, feature=y,
                           margin=a-max(x, y), above_both=int(a > max(x, y)+1e-12),
                           plotted=int(d in FIGURE2 and k != "acc"),
                           wins=sum(u > max(v, w)+1e-12 for u, v, w in zip(*data)))


def contrasts(fits, *, profiles=PROFILES, seeds=None):
    if seeds is None:
        seeds = SEEDS
    old, new = profiles
    prev, ref_sync = profiles[old]
    curr, sync = profiles[new]
    pairs = [(old, curr, prev, "semi"), ("unsup", curr, curr, "unsup"),
             ("sync"+old[1:], sync, ref_sync, "semi")]
    for ref, b, r, m in pairs:
        for d in (*SHAPES, "all"):
            keys = [(x, i) for x in SHAPES if x == d or d == "all" for i in seeds]
            for k in SCORES:
                full = [fits[x, b, i, "semi"][k] for x, i in keys]
                base = [fits[x, r, i, m][k] for x, i in keys]
                delta = [u-v for u, v in zip(full, base)]
                yield dict(control=ref, dataset=d, metric=k, n=len(keys), full=mean(full),
                           reference=mean(base), delta=mean(delta), sd=stdev(delta),
                           wins=sum(x > 1e-12 for x in delta), ties=sum(abs(x) <= 1e-12 for x in delta))


def costs(fits, *, profiles=PROFILES, seeds=None):
    if seeds is None:
        seeds = SEEDS
    old, new = profiles
    # Times are charged per fit, including shared work. Pair by dataset/seed.
    for d in SHAPES:
        for i in seeds:
            result = dict(dataset=d, seed=i)
            for unit, pre, fit in [("cpu", "pre_cpu", "fit_cpu"), ("wall", "pre_s", "fit_s")]:
                for profile, (b, _) in profiles.items():
                    row = fits[d, b, i, "semi"]
                    result[profile+"_"+unit] = float(row[pre])+float(row[fit])
                    if result[profile+"_"+unit] <= 0:
                        raise ValueError(f"Nonpositive {unit} time for {profile} {d} {i}")
                result["speed_"+unit] = result[old+"_"+unit]/result[new+"_"+unit]
            yield result


def intervals(fits, resamples=5000, *, profiles=PROFILES, seeds=None):
    """Resample paired training seeds within each fixed dataset.

    Only measures initialization and split variability on the five observed
    matrices. K-means replicates are never treated as independent samples.
    """
    if seeds is None:
        seeds = SEEDS
    prev, curr = (regular for regular, _ in profiles.values())
    rng = Random(160601)
    for k in SCORES:
        differences = []
        for d in SHAPES:
            differences.append([fits[d, curr, i, "semi"][k] -
                                fits[d, prev, i, "semi"][k] for i in seeds])
        n = len(seeds)*len(SHAPES)
        values = sorted(sum(rng.choice(group) for group in differences for _ in seeds)/n
                        for _ in range(resamples))
        yield dict(metric=k, delta=mean(map(mean, differences)), low=values[resamples//40],
                   high=values[-1-resamples//40], resamples=resamples)


def component_tables(folder, *, labels=("v15", "chain", "filter", "parallel", "joint"),
                     seeds=(621, 622)):
    fits, _ = load(folder, SHAPES, seeds, {"part_"+name: "semi" for name in labels})
    rows = []

    def cpu(row):
        return float(row["pre_cpu"])+float(row["fit_cpu"])

    for d in (*SHAPES, "all"):
        keys = [(x, i) for x in SHAPES if x == d or d == "all" for i in seeds]
        for name in labels:
            group = [fits[x, "part_"+name, i, "semi"] for x, i in keys]
            ref = [fits[x, "part_"+labels[0], i, "semi"] for x, i in keys]
            rows.append(dict(dataset=d, profile=name, trials=len(keys),
                             **{k: mean(r[k] for r in group) for k in SCORES},
                             wins=sum(r["acc"] > t["acc"]+1e-12 for r, t in zip(group, ref)),
                             speed_cpu=median(cpu(t)/cpu(r) for r, t in zip(group, ref))))
    return dict(component_fits=list(fits.values()), components=rows)


def cross_tables(folder, fits, *, profiles=PROFILES, seeds=None):
    if seeds is None:
        seeds = SEEDS
    reference = next(iter(profiles.values()))[0]
    ceilings = {"Y": .1, "O": .2}
    inventory(folder, {f"{d}_{i}.csv" for d in ceilings for i in seeds})
    rows, summary = [], []
    for d, ceiling in ceilings.items():
        for i in seeds:
            raw = read(folder/f"{d}_{i}.csv")
            if len(raw) != 80:
                raise ValueError(f"Expected eight fits and ten starts each for {d} {i}")
            schedule = {tuple(float(r["step"+str(t)]) for t in (1, 2, 3)) for r in raw}
            if len(schedule) != 1 or any(not 0 < s <= ceiling for s in next(iter(schedule))):
                raise ValueError(f"Mismatched cross-version path for {d} {i}")
            initial = float(raw[0]["initial"])
            if not isclose(initial, float(fits[d, reference, i, "semi"]["initial"])):
                raise ValueError(f"Initial loss changed in {d} {i}")
            by = defaultdict(list)
            for r in raw:
                if (int(r["seed"]) != i or float(r["initial"]) != initial
                        or not 0 <= float(r["loss"]) <= initial):
                    raise ValueError(f"Invalid cross-version fit for {d} {i}")
                by[r["profile"], r["model"]].append(r)
            for profile in profiles:
                for model in FACTOR.split():
                    group = by[profile, model]
                    values = starts(group)
                    rows.append(dict(dataset=d, profile=profile, model=model, seed=i,
                                     initial=initial, loss=float(group[0]["loss"]),
                                     **{k: group[0][k] for k in ("step1", "step2", "step3")},
                                     **dict(zip(SCORES, map(mean, zip(*values))))))
        for name in profiles:
            for k in SCORES + ("loss_reduction",):
                full, right, left, neither = [
                    [1-r["loss"]/r["initial"] if k == "loss_reduction" else r[k] for r in rows
                     if r["dataset"] == d and r["model"] == m and r["profile"] == name]
                    for m in FACTOR.split()]
                margins = [a-max(b, c) for a, b, c in zip(full, right, left)]
                summary.append(dict(dataset=d, profile=name, metric=k, full=mean(full),
                                    right_only=mean(right), left_only=mean(left), neither=mean(neither),
                                    margin=mean(margins), wins=sum(x > 1e-12 for x in margins)))
    return dict(cross_fits=rows, cross_effects=summary)


def budget_tables(folder, components, alternative="bounded"):
    datasets, seeds = ("O", "C"), (621, 622)
    inventory(folder, {f"{d}_{i}.csv" for d in datasets for i in seeds})
    rows = []
    for d in datasets:
        n = SHAPES[d][1]
        for i in seeds:
            records = read(folder/f"{d}_{i}.csv")
            refs = 256 if alternative == "bounded" else n
            if len(records) != 20 or len({r["initial"] for r in records}) != 1:
                raise ValueError(f"Unpaired bounded fits in {d} {i}")
            both = {}
            for k, name in enumerate(("joint", alternative)):
                group = [r for r in records if r["profile"] == name]
                values = starts(group)
                meta = group[0]
                if (meta["dataset"] != d or int(meta["seed"]) != i
                        or int(meta["refs"]) != (refs if k else n)
                        or int(meta["position"]) != (1+k if i % 2 else 2-k)
                        or not 0 <= float(meta["loss"]) <= float(meta["initial"]) < float("inf")
                        or not all(0 < float(meta[t]) < float("inf") for t in ("fit_cpu", "fit_s"))):
                    raise ValueError(f"Invalid bounded comparison {d} {i}")
                both[name] = dict(profile=name, **{t: float(meta[t]) for t in ("fit_cpu", "fit_s")},
                                  **dict(zip(SCORES, map(mean, zip(*values)))))
                if name == "joint" and components is not None:
                    ref = read(components/f"{d}_part_joint_{i}.csv")
                    if starts(ref) != values or any(ref[0][k] != meta[k] for k in ("initial", "loss")):
                        raise ValueError(f"Different unbounded fits for {d} {i}")
            a, b = both["joint"], both[alternative]
            rows.append(dict(dataset=d, seed=i, refs=n, limit=refs, fraction=refs/n,
                             speed_cpu=a["fit_cpu"]/b["fit_cpu"], speed_wall=a["fit_s"]/b["fit_s"],
                             **{p+"_"+k: r[k] for p, r in both.items() for k in SCORES+("fit_cpu","fit_s")}))
    return rows


def summarize(folder, out, components=None, cross=None, budget=None, stationary=None):
    fits, paths = load(folder, SHAPES, SEEDS, BLOCKS)
    sync = {b: SEEDS for _, b in PROFILES.values()}
    paired = factorial(fits, sync)
    papers = table2(fits, {v: (a, SEEDS) for v, (a, _) in PROFILES.items()})
    tables = dict(fits=list(fits.values()), schedules=list(schedules(folder, fits, paths)),
                  table2=papers, factorial=paired, effects=list(effects(paired, sync)),
                  figure2=list(architecture(fits)), pairs=list(contrasts(fits)),
                  costs=list(costs(fits)), intervals=list(intervals(fits)))
    if cross is not None:
        tables.update(cross_tables(cross, fits))
    if components is not None:
        tables.update(component_tables(components))
    if budget is not None:
        tables["budget"] = budget_tables(budget, components)
    if stationary is not None:
        tables["stationary"] = budget_tables(stationary, components, "stationary")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(out/(name+".csv"), rows)
    for v, (_, b) in PROFILES.items():
        rows = [x for x in papers if x["profile"] == v]
        wins = next(x["wins"] for x in tables["effects"] if x["dataset"] == "all"
                    and x["block"] == b and x["metric"] == "acc")
        fig = sum(x["above_both"] for x in tables["figure2"] if x["profile"] == v and x["plotted"])
        print(v, sum(x["meets"] for x in rows), "/30 means,",
              sum(x["count"] for x in rows), "/180 comparisons,", wins, "/30 freeze,", fig, "/6 Figure 2")
    print("Descriptive median CPU ratio", median(r["speed_cpu"] for r in tables["costs"]))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--budget", type=Path)
    parser.add_argument("--stationary", type=Path)
    parser.add_argument("--cross", type=Path)
    parser.add_argument("--components", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
