"""Compare V16 and V17 on matching masks. Use a fit as the unit of analysis."""
import argparse
from pathlib import Path
from math import isclose
from statistics import mean, median

from v6_summary import SHAPES, SCORES, write, read
from v8_summary import FACTOR, factorial, table2
from v13_summary import effects, inventory
from v15_summary import load
from v14_summary import starts
from v16_summary import (architecture, component_tables, contrasts, costs,
                         cross_tables, intervals, schedules)
from v17_attribution import attribution

SEEDS = tuple(range(701, 707))
PROFILES = {"v16": ("full16", "sync16"), "v17": ("full17", "sync17")}
BLOCKS = {b: models for a, s in PROFILES.values()
          for b, models in [(a, "unsup semi basis feature"), (s, FACTOR)]}
CONTROLS = ("v16", "control", "raw", "oneway", "refresh", "joint")


def checks(components):
    """Paired differences against alternatives on the two component seeds."""
    index = {(r["dataset"], int(r["seed"]), r["block"]): r for r in components}
    for d in (*SHAPES, "all"):
        keys = [(x, i) for x in SHAPES if d in (x, "all") for i in (721, 722)]
        for label in CONTROLS[:-1]:
            pairs = [(index[x, i, "part_joint"], index[x, i, "part_"+label]) for x, i in keys]
            if label == "refresh" and d in ("AR", "P27"):
                for a, b in pairs:
                    if any(a[k] != b[k] for k in (*SCORES, "loss", "step_sum")):
                        raise ValueError(f"Unexpected kernel change on {d}")
            if any(float(r[k]) <= 0 for pair in pairs for r in pair for k in ("fit_cpu", "fit_s")):
                raise ValueError(f"Invalid component time on {d}")
            yield dict(dataset=d, control=label, trials=len(keys),
                       **{k: mean(a[k]-b[k] for a, b in pairs) for k in SCORES},
                       wins=sum(a["acc"]-b["acc"] > 1e-12 for a, b in pairs),
                       **{k: median(float(b[k])/float(a[k]) for a, b in pairs)
                          for k in ("fit_cpu", "fit_s")})


def probes(folder):
    """One timing observation per three-mask batch, independent of profile."""
    seeds = (731, 732)
    inventory(folder, {f"{d}_{i}.csv" for d in SHAPES for i in seeds})
    times = ("separate_cpu", "batch_cpu", "separate_wall", "batch_wall")
    for d in SHAPES:
        for i in seeds:
            rows = read(folder/f"{d}_{i}.csv")
            if len(rows) != 2 or {r["profile"] for r in rows} != set(PROFILES):
                raise ValueError(f"Incomplete label probe for {d} {i}")
            a, b = sorted(rows, key=lambda r: r["profile"])
            if any(a[k] != b[k] for k in (*times, "step")) or not 0 < float(a["step"]) <= 1:
                raise ValueError(f"Unpaired probe for {d} {i}")
            for r in rows:
                if (r["dataset"] != d or int(r["seed"]) != i or int(r["masks_equal"]) != 3
                        or not all(0 <= float(r[k]) < float("inf") for k in "FLSRH")
                        or not all(0 < float(r[k]) < float("inf") for k in times)):
                    raise ValueError(f"Invalid label probe for {d} {i}")
            if any(float(a[k]) != 0 for k in "FLS"):
                raise ValueError(f"V16 first basis step depended on labels for {d} {i}")
            yield dict(dataset=d, seed=i, step=float(a["step"]),
                       **{r["profile"]+"_"+k: float(r[k]) for r in (a, b) for k in "FLSRH"},
                       **{k: float(a[k]) for k in times},
                       speed_cpu=float(a["separate_cpu"])/float(a["batch_cpu"]),
                       speed_wall=float(a["separate_wall"])/float(a["batch_wall"]))


def matched_centers(folder, fits):
    """Replay V17 against the main run with sample indices held fixed."""
    inventory(folder, {f"{d}_sync17_{i}.csv" for d in SHAPES for i in SEEDS})
    updated = {}
    for d, (_, n, k) in SHAPES.items():
        for i in SEEDS:
            raw = read(folder/f"{d}_sync17_{i}.csv")
            if len(raw) != 40:
                raise ValueError(f"Expected four fits in {d} {i}")
            centers = {}
            for r in raw:
                point = int(r["repeat"])
                indices = tuple(map(int, r["centers"].split()))
                if (r["dataset"] != d or int(r["seed"]) != i or len(indices) != k
                        or len(set(indices)) != k or min(indices) < 1 or max(indices) > n
                        or centers.setdefault(point, indices) != indices):
                    raise ValueError(f"Incorrect or unequal initial centers in {d} {i}")
            for name in FACTOR.split():
                key = d, "sync17", i, name
                group = [dict(r, centers="") for r in raw if r["model"] == name]
                values = starts(group)
                ref = fits[key]
                if not isclose(float(group[0]["loss"]), float(ref["loss"]), rel_tol=1e-10):
                    raise ValueError(f"Replay changed the training loss in {key}")
                updated[key] = dict(ref, **dict(zip(SCORES, map(mean, zip(*values)))))
    sync = {"sync17": SEEDS}
    rows = factorial(updated, sync)
    return dict(center_scores=[dict(dataset=d, seed=i, model=m, **{k: r[k] for k in SCORES})
                               for (d, _, i, m), r in updated.items()],
                center_effects=[r for r in effects(rows, sync) if r["metric"] in SCORES])


def summarize(folder, out, components=None, cross=None, probe=None, centers=None, confirm=None):
    fits, paths = load(folder, SHAPES, SEEDS, BLOCKS)
    opts = dict(profiles=PROFILES, seeds=SEEDS)
    sync = {s: SEEDS for _, s in PROFILES.values()}
    paired = factorial(fits, sync)
    papers = table2(fits, {v: (a, SEEDS) for v, (a, _) in PROFILES.items()})
    tables = dict(fits=list(fits.values()), schedules=list(schedules(folder, fits, paths, **opts)),
                  table2=papers, factorial=paired, effects=list(effects(paired, sync)),
                  figure2=list(architecture(fits, **opts)), pairs=list(contrasts(fits, **opts)),
                  costs=list(costs(fits, **opts)), intervals=list(intervals(fits, **opts)),
                  attribution=attribution(fits, SEEDS, paths=paths))
    if centers is not None:
        tables.update(matched_centers(centers, fits))
    if confirm is not None:
        extra = component_tables(confirm, labels=("v16", "control", "joint"), seeds=(741, 742, 743))
        tables["confirm_fits"] = extra["component_fits"]
        tables["confirm"] = extra["components"]
    if probe is not None:
        tables["probe"] = list(probes(probe))
    if components is not None:
        for d in ("AR", "P27"):
            for seed in (721, 722):
                def scores(name):
                    return starts(read(components/f"{d}_part_{name}_{seed}.csv"))
                if scores("joint") != scores("refresh"):
                    raise ValueError(f"Unexpected kernel change on {d} {seed}")
        tables.update(component_tables(components, labels=CONTROLS, seeds=(721, 722)))
        tables["comparisons"] = list(checks(tables["component_fits"]))
    if cross is not None:
        tables.update(cross_tables(cross, fits, **opts))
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
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--components", type=Path)
    parser.add_argument("--cross", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--centers", type=Path)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
