"""Paired V14/V15 study. Ten starts per representation form one observation."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import v8_summary as base
from v6_summary import SHAPES, METRICS, SCORES, read, write
from v11_summary import trajectory, validate
from v12_comparisons import FIGURE2
from v13_summary import inventory, effects

SEEDS = tuple(range(501, 507))
STRESS = tuple(range(521, 533))
QUARTETS = {"sync_parallel": "ref", "sync": "dual"}
MODELS = {"ref": "unsup semi basis feature", "dual": "semi basis feature restart",
          **dict.fromkeys(QUARTETS, base.FACTOR)}
STRESS_MODELS = {"stress": "baseline restart metric semi"}


def check_steps(group, fit, key):
    d, block, seed, model = key
    if len(group) != 3 or any((r["dataset"], r["block"], int(r["seed"]), r["model"]) !=
                              (d, block, seed, model) for r in group):
        raise ValueError(f"Wrong trace identifiers or budget for {key}")
    return trajectory(group, fit, key)


def same_start(rows, key):
    common = ("decay", "rank", "damping", "pre_steps", "initial", "coverage", "majority", "alpha")
    if any(len({r[k] for r in rows}) != 1 for k in common):
        raise ValueError(f"Inconsistent paired initialization for {key}")


def load(folder, datasets, seeds, models):
    files = {f"{d}_{b}_{i}.csv" for d in datasets for i in seeds for b in models}
    inventory(folder, files)
    inventory(folder/"traces", files)
    fits, paths = {}, {}
    for d in datasets:
        for i in seeds:
            paired = []
            for b, names in models.items():
                file = f"{d}_{b}_{i}.csv"
                runs, traces = defaultdict(list), defaultdict(list)
                for r in read(folder/file):
                    if (r["dataset"], r["block"], int(r["seed"])) != (d, b, i):
                        raise ValueError(f"Wrong key in {file}")
                    runs[r["model"]].append(r)
                for r in read(folder/"traces"/file):
                    traces[r["model"]].append(r)
                if set(runs) != set(names.split()) or set(traces) != set(runs):
                    raise ValueError(f"Missing or unexpected fits in {file}")
                for m in names.split():
                    key = d, b, i, m
                    fit = validate(key, runs[m])
                    paths[key] = check_steps(traces[m], fit, key)
                    fits[key] = fit
                    if m not in ("unsup", "basis", "feature"):
                        paired.append(fit)
                same_start(paired, (d, i))
                if any(r["model"] != "unsup" and (r["majority"], r["coverage"]) !=
                       (paired[0]["majority"], paired[0]["coverage"]) for r in fits_for(fits, d, b, i, names)):
                    raise ValueError(f"Unpaired label masks in {file}")
    return fits, paths


def fits_for(fits, d, b, i, names):
    return [fits[d, b, i, m] for m in names.split()]


def schedules(paths):
    for d in SHAPES:
        for i in SEEDS:
            for b, original in QUARTETS.items():
                p = paths[d, b, i, "semi"]
                normal = paths[d, original, i, "semi"]
                if any(paths[d, b, i, m] != p for m in base.FACTOR.split()) or any(
                        x > y for x, y in zip(p, normal)):
                    raise ValueError(f"Unmatched steps in {d} {i} {b}")
                yield dict(dataset=d, seed=i, block=b, reduced=int(p != normal),
                           step1=p[0], step2=p[1], step3=p[2], original_sum=sum(normal),
                           synchronized_sum=sum(p))


def architecture(fits):
    for b in ("ref", "dual"):
        for d in SHAPES:
            for k in METRICS:
                groups = [[fits[d, b, i, m][k] for i in SEEDS] for m in ("semi", "basis", "feature")]
                a, x, y = map(mean, groups)
                gap = a - max(x, y)
                yield dict(block=b, dataset=d, metric=k, plotted=int(d in FIGURE2 and k != "acc"),
                           full=a, basis=x, feature=y, margin=gap, above_both=int(gap > 1e-12),
                           wins=sum(u > max(v, w) + 1e-12 for u, v, w in zip(*groups)))


def paired(fits):
    for name, block, model in [("v14", "ref", "semi"), ("recovery", "dual", "restart"),
                               ("unsupervised", "ref", "unsup")]:
        for d in (*SHAPES, "all"):
            keys = [(x, i) for x in SHAPES if x == d or d == "all" for i in SEEDS]
            for k in SCORES:
                a = [fits[x, "dual", i, "semi"][k] for x, i in keys]
                b = [fits[x, block, i, model][k] for x, i in keys]
                diff = [u-v for u, v in zip(a, b)]
                yield dict(control=name, dataset=d, metric=k, trials=len(a),
                           full=mean(a), reference=mean(b), delta=mean(diff), sd=stdev(diff),
                           wins=sum(v > 1e-12 for v in diff), ties=sum(abs(v) <= 1e-12 for v in diff))


def stress_rows(fits, paths):
    for m in STRESS_MODELS["stress"].split():
        keys = [("O", "stress", i, m) for i in STRESS]
        for k in SCORES:
            scores = [fits[key][k] for key in keys]
            deltas = [s-fits["O", "stress", i, "baseline"][k] for s, i in zip(scores, STRESS)]
            yield dict(model=m, metric=k, seeds=len(keys), mean=mean(scores), sd=stdev(scores),
                       low=min(scores), high=max(scores), delta=mean(deltas),
                       wins=sum(v > 1e-12 for v in deltas), ties=sum(abs(v) <= 1e-12 for v in deltas),
                       mean_step_sum=mean(sum(paths[key]) for key in keys),
                       truncated=sum(sum(paths[key]) < .75-1e-12 for key in keys))


def cross_rows(folder, fits):
    """A common path across both versions in addition to within-version sync."""
    from math import isclose
    from v14_summary import starts

    inventory(folder, {f"O_{i}.csv" for i in SEEDS})
    profiles = ("v14", "v15")
    groups = base.FACTOR.split()
    for i in SEEDS:
        records = read(folder/f"O_{i}.csv")
        by = defaultdict(list)
        for r in records:
            by[r["profile"], r["model"]].append(r)
        if set(by) != {(v, m) for v in profiles for m in groups}:
            raise ValueError(f"Incorrect eight-way comparison for {i}")
        steps = {tuple(float(r[k]) for k in ("step1", "step2", "step3")) for r in records}
        if len(steps) != 1 or not all(0 < x <= .2 for x in next(iter(steps))):
            raise ValueError(f"Inconsistent eight-way schedule for {i}")
        init = {float(r["initial"]) for r in records}
        target = float(fits["O", "ref", i, "semi"]["initial"])
        if len(init) != 1 or not isclose(next(iter(init)), target):
            raise ValueError(f"Inconsistent eight-way initialization for {i}")
        for v in profiles:
            for m in groups:
                part = by[v, m]
                starts(part)
                row = part[0]
                if int(row["seed"]) != i or not 0 <= float(row["loss"]) <= target*(1+1e-10):
                    raise ValueError(f"Unmatched eight-way fit for {i}")
                yield dict(seed=i, profile=v, model=m, initial=row["initial"], loss=row["loss"],
                           **{k: row[k] for k in ("step1", "step2", "step3")},
                           **{k: mean(float(x[k]) for x in part) for k in SCORES})


def cross_effects(rows):
    for v in ("v14", "v15"):
        for k in SCORES + ("loss_reduction",):
            scores = {}
            for r in rows:
                if r["profile"] == v:
                    scores[r["seed"], r["model"]] = (1-float(r["loss"])/float(r["initial"])
                                                      if k == "loss_reduction" else r[k])
            full, right, left, fixed = [[scores[i, m] for i in SEEDS] for m in base.FACTOR.split()]
            gaps = [a-max(x, y) for a, x, y in zip(full, right, left)]
            yield dict(profile=v, metric=k, full=mean(full), right_only=mean(right),
                       left_only=mean(left), neither=mean(fixed), margin=mean(gaps),
                       wins=sum(x > 1e-12 for x in gaps))


GEOMETRY_SEEDS = tuple(range(551, 557))
GEOMETRY = {"arch_joint": "semi basis feature", "arch_tangent": "semi basis feature",
            "sync_joint": base.FACTOR, "sync_tangent": base.FACTOR}


def geometry_tables(folder):
    data, paths = load(folder, FIGURE2, GEOMETRY_SEEDS, GEOMETRY)
    chains, common, effects_by_mask = [], [], []
    for variant in ("joint", "tangent"):
        arch, sync = "arch_"+variant, "sync_"+variant
        for d in FIGURE2:
            for i in GEOMETRY_SEEDS:
                path = paths[d, sync, i, "semi"]
                original = paths[d, arch, i, "semi"]
                if (any(paths[d, sync, i, m] != path for m in base.FACTOR.split())
                        or any(x > y for x, y in zip(path, original))):
                    raise ValueError(f"Invalid geometry replay for {d} {i}")
                common.append(dict(profile=variant, dataset=d, seed=i, step1=path[0],
                                   step2=path[1], step3=path[2], reduced=int(path != original)))
                for k in METRICS + ("loss_reduction",):
                    quartet = fits_for(data, d, sync, i, base.FACTOR)
                    a, right, left, z = [r[k] if k != "loss_reduction" else
                                         1-float(r["loss"])/float(r["initial"]) for r in quartet]
                    gap = a-max(left, right)
                    effects_by_mask.append(dict(profile=variant, dataset=d, seed=i, metric=k,
                                                full=a, left_only=left, right_only=right, neither=z,
                                                margin=gap, win=int(gap > 1e-12)))
            for k in METRICS:
                full, basis, feature = [[data[d, arch, i, m][k] for i in GEOMETRY_SEEDS]
                                        for m in GEOMETRY[arch].split()]
                a, x, y = map(mean, (full, basis, feature))
                gap = a-max(x, y)
                chains.append(dict(profile=variant, dataset=d, metric=k, full=a, basis=x, feature=y,
                                   margin=gap, plotted=int(k != "acc"), above_both=int(gap > 1e-12),
                                   wins=sum(u > max(v, w)+1e-12 for u, v, w in zip(full, basis, feature))))
    return dict(geometry_fits=list(data.values()), geometry_schedules=common,
                geometry_figure2=chains, geometry_effects=effects_by_mask)


def summarize(folder, out, stress=None, clocks=None, cross=None, geometry=None):
    fits, paths = load(folder, SHAPES, SEEDS, MODELS)
    rows = base.factorial(fits, {b: SEEDS for b in QUARTETS})
    tables = dict(fits=list(fits.values()), schedules=list(schedules(paths)), factorial=rows,
                  effects=list(effects(rows, QUARTETS)), figure2=list(architecture(fits)),
                  pairs=list(paired(fits)))
    # No V15 option is active for unlabeled fits. Use that shared record
    # exactly once per profile rather than creating a second measurement.
    lookup = dict(fits)
    for d in SHAPES:
        for i in SEEDS:
            lookup[d, "dual", i, "unsup"] = fits[d, "ref", i, "unsup"]
            lookup[d, "restart", i, "unsup"] = fits[d, "ref", i, "unsup"]
            lookup[d, "restart", i, "semi"] = fits[d, "dual", i, "restart"]
    profiles = {"v14": ("ref", SEEDS), "restart": ("restart", SEEDS), "v15": ("dual", SEEDS)}
    tables["table2"] = base.table2(lookup, profiles)
    if stress is not None:
        extra, steps = load(stress, ("O",), STRESS, STRESS_MODELS)
        tables["coil_fits"] = list(extra.values())
        tables["coil_stability"] = list(stress_rows(extra, steps))
    if geometry is not None:
        tables.update(geometry_tables(geometry))
    if cross is not None:
        tables["cross_fits"] = list(cross_rows(cross, fits))
        tables["cross_effects"] = list(cross_effects(tables["cross_fits"]))
    if clocks is not None:
        tables["timing"] = list(timing(clocks))
    out.mkdir(parents=True, exist_ok=True)
    for name, values in tables.items():
        write(out/(name+".csv"), values)
    for profile in profiles:
        group = [r for r in tables["table2"] if r["profile"] == profile]
        print(profile, sum(r["meets"] for r in group), "/30 means,", sum(r["count"] for r in group),
              f"/{len(group)*len(SEEDS)} individual comparisons")
    return tables


def timing(folder):
    inventory(folder, {f"{d}.csv" for d in SHAPES})
    for d in SHAPES:
        records = read(folder/f"{d}.csv")
        if len(records) != 6:
            raise ValueError(f"Incomplete timing in {d}")
        for i in (541, 542):
            names = ("v14", "v15", "batch")
            order = names if i == 541 else names[::-1]
            group = [r for r in records if int(r["seed"]) == i]
            by = {r["profile"]: r for r in group}
            if set(by) != set(names):
                raise ValueError(f"Missing timing profile in {d}")
            if any(len({r[k] for r in group}) != 1 for k in ("initial", "pre_cpu", "pre_wall")):
                raise ValueError(f"Unpaired pretraining for {d}")
            for name in names:
                row = by[name]
                if (row["dataset"] != d or int(row["position"]) != order.index(name)+1
                        or int(row["masks"]) != 3 or int(row["matched"]) != int(name != "v14")
                        or not 0 <= float(row["loss"]) <= float(row["initial"]) < float("inf")
                        or any(not 0 < float(row[k]) < float("inf") for k in
                               ("pre_cpu", "pre_wall", "fit_cpu", "fit_wall"))):
                    raise ValueError(f"Invalid clocks or objective in {d} {i} {name}")
            if by["v15"]["loss"] != by["batch"]["loss"]:
                raise ValueError(f"Batch and separate objectives differ in {d} {i}")
            times = {}
            for unit in ("cpu", "wall"):
                prep = float(by["v15"]["pre_"+unit])
                costs = {k: float(r["fit_"+unit]) for k, r in by.items()}
                for k in names:
                    times[k+"_"+unit] = prep+costs[k]
                times["batch_over_cached_"+unit] = (prep+costs["v15"])/(prep+costs["batch"])
                times["batch_over_v14_"+unit] = (prep+costs["v14"])/(prep+costs["batch"])
                times["batch_fit_speed_"+unit] = costs["v15"]/costs["batch"]
            yield dict(dataset=d, seed=i, **times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cross", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--stress", type=Path)
    parser.add_argument("--clocks", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
