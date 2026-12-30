"""Audit paired V17/V18 training and estimate the effect of each side."""
import argparse
from math import isclose
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import mean, median

# Keep historical summaries and their relative inputs in one directory.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "archive"))

from v6_summary import SHAPES, SCORES, read, write
from v8_summary import FACTOR, factorial, table2
from v13_summary import effects, inventory
from v14_summary import starts
from v15_summary import load, same_start
from v16_summary import (architecture, component_tables, contrasts, costs,
                         cross_tables, intervals, schedules)
from v17_attribution import attribution, TOL

SEEDS = tuple(range(801, 807))
PROFILES = {"v17": ("full17", "sync17"), "v18": ("full18", "sync18")}
BLOCKS = {b: models for a, s in PROFILES.values()
          for b, models in [(a, "unsup semi basis feature"), (s, FACTOR)]}
CONTROLS = ("v17", "fast", "coupled", "joint")


def matched_centers(folder, fits, sync):
    """Check center IDs and final training loss for each of the eight fits."""
    inventory(folder, {f"{d}_{b}_{i}.csv" for d in SHAPES for b in sync for i in SEEDS})
    updated = {}
    for d, (_, n, k) in SHAPES.items():
        for i in SEEDS:
            centers = {}
            for b in sync:
                raw = read(folder/f"{d}_{b}_{i}.csv")
                if len(raw) != 40:
                    raise ValueError(f"Expected four fits in {d} {b} {i}")
                for r in raw:
                    j = int(r["repeat"])
                    ids = tuple(map(int, r.pop("centers").split()))
                    if (r["dataset"] != d or int(r["seed"]) != i or len(ids) != k
                            or len(set(ids)) != k or min(ids) < 1 or max(ids) > n
                            or centers.setdefault(j, ids) != ids):
                        raise ValueError(f"Invalid or unequal center IDs in {d} {b} {i}")
                for m in FACTOR.split():
                    key = d, b, i, m
                    group = [r for r in raw if r["model"] == m]
                    scores = starts(group)
                    ref = fits[key]
                    if not isclose(float(group[0]["loss"]), float(ref["loss"]), rel_tol=1e-10):
                        raise ValueError(f"Training loss changed in matched-center scores {key}")
                    updated[key] = dict(ref, **dict(zip(SCORES, map(mean, zip(*scores)))))
    return updated


def draws(groups, resamples):
    """Share bootstrap draws across contrasts, stratified by fixed dataset."""
    rng = Random(180801)
    n = len(SEEDS)
    return [itemgetter(*(d*n+rng.randrange(n) for d in range(groups) for _ in SEEDS))
            for _ in range(resamples)]


def paired_summary(block, dataset, control, metric, full, reference, sample):
    delta = [x-y for x, y in zip(full, reference)]
    n = len(delta)
    boot = sorted(sum(take(delta))/n for take in sample)
    tail = len(boot)//40
    return dict(block=block, dataset=dataset, control=control, metric=metric, trials=n,
                full=mean(full), reference=mean(reference), delta=mean(delta),
                wins=sum(x > TOL for x in delta), ties=sum(abs(x) <= TOL for x in delta),
                low=boot[tail], high=boot[-1-tail], resamples=len(boot))


def freeze_pairs(rows, sync, *, replay=False, resamples=5000):
    """Compare with each freeze and the per-seed stronger single side.

    K-means starts have already been averaged. The sync17 contrast pairs
    versions on the same split, with steps synchronized within each version.
    Only the separate cross experiment also synchronizes steps across versions.
    In block "change", full and reference are V18 and V17 paired margins
    (both minus control). Wins count splits on which this margin increased.
    "stronger" is chosen separately per seed, metric and solver version.
    """
    index = {(r["dataset"], r["block"], r["seed"], r["metric"]): r for r in rows}
    # The control name specifies which side is frozen.
    fields = {"fixed_left": "right_only", "fixed_right": "left_only", "fixed_both": "neither"}
    metrics = SCORES if replay else SCORES + ("loss_reduction",)
    sample = {g: draws(g, resamples) for g in {1, len(SHAPES)}}
    old, new = sync
    for d in (*SHAPES, "all"):
        datasets = list(SHAPES) if d == "all" else [d]
        take = sample[len(datasets)]
        for metric in metrics:
            full, margins = {}, {}
            for b in sync:
                group = [index[x, b, i, metric] for x in datasets for i in SEEDS]
                full[b] = [r["full"] for r in group]
                refs = {m: [r[field] for r in group] for m, field in fields.items()}
                refs["stronger"] = [max(r["right_only"], r["left_only"]) for r in group]
                margins[b] = {}
                for ctrl, ref in refs.items():
                    margins[b][ctrl] = [x-y for x, y in zip(full[b], ref)]
                    yield paired_summary(b, d, ctrl, metric, full[b], ref, take)
            yield paired_summary(new, d, old, metric, full[new], full[old], take)
            for ctrl in margins[new]:
                yield paired_summary("change", d, ctrl, metric, margins[new][ctrl], margins[old][ctrl], take)


def fit_ratios(old, new):
    """Ratios excluding evaluation. A ratio greater than one indicates a speedup."""
    out = {}
    for unit, pre, fit in (("cpu", "pre_cpu", "fit_cpu"), ("wall", "pre_s", "fit_s")):
        a, b = float(old[fit]), float(new[fit])
        if not all(0 < t < float("inf") for t in (a, b)):
            raise ValueError(f"Invalid fit time for {fit}")
        out["speed_"+unit] = (a+float(old[pre]))/(b+float(new[pre]))
        out["fit_speed_"+unit] = a/b
    return out


def median_ratios(pairs):
    ratios = [fit_ratios(a, b) for a, b in pairs]
    return {k: median(r[k] for r in ratios) for k in ratios[0]}


def timing(fits):
    """Descriptive median paired ratios, including and excluding pretraining."""
    old, new = (regular for regular, _ in PROFILES.values())
    for d in (*SHAPES, "all"):
        subset = [(fits[x, old, i, "semi"], fits[x, new, i, "semi"])
                  for x in SHAPES if d in ("all", x) for i in SEEDS]
        yield dict(dataset=d, n=len(subset), **median_ratios(subset))


def controls(folder, labels, seeds, name):
    tables = component_tables(folder, labels=labels, seeds=seeds)
    raw = tables["component_fits"]
    fits = {(r["dataset"], r["block"], int(r["seed"])): r for r in raw}
    for row in tables["components"]:
        pairs = [(fits[d, "part_"+labels[0], i], fits[d, "part_"+row["profile"], i])
                 for d in SHAPES if row["dataset"] in ("all", d) for i in seeds]
        row.update(median_ratios(pairs))
    return {name+"_fits": raw, name+"s" if name == "component" else name: tables["components"]}


def fast_check(folder, fits):
    """Compare the follow-up preview-only fits to the same V17 splits."""
    new, _ = load(folder, SHAPES, SEEDS, {"part_fast": "semi"})
    rows = []
    for d in (*SHAPES, "all"):
        keys = [(x, i) for x in SHAPES if d in ("all", x) for i in SEEDS]
        old = [fits[x, "full17", i, "semi"] for x, i in keys]
        group = [new[x, "part_fast", i, "semi"] for x, i in keys]
        for key, a, b in zip(keys, old, group):
            same_start([a, b], key)
        for profile, samples in (("v17", old), ("fast", group)):
            rows.append(dict(dataset=d, profile=profile, trials=len(keys),
                             **{k: mean(r[k] for r in samples) for k in SCORES},
                             wins=sum(r["acc"] > a["acc"]+TOL for r, a in zip(samples, old)),
                             **median_ratios(list(zip(old, samples)))))
    profiles = {"v17": ("full17", None), "fast": ("part_fast", None)}
    ci = intervals({**fits, **new}, profiles=profiles, seeds=SEEDS)
    return dict(fast_fits=list(new.values()), fast=rows, fast_intervals=list(ci))


def summarize(folder, out, components=None, centers=None, cross=None, confirm=None, fast=None):
    fits, paths = load(folder, SHAPES, SEEDS, BLOCKS)
    opts = dict(profiles=PROFILES, seeds=SEEDS)
    sync = {s: SEEDS for _, s in PROFILES.values()}
    attr = attribution(fits, SEEDS, paths=paths, blocks=sync)
    paired = factorial(fits, sync)
    papers = table2(fits, {v: (a, SEEDS) for v, (a, _) in PROFILES.items()})
    tables = dict(fits=list(fits.values()), schedules=list(schedules(folder, fits, paths, **opts)),
                  table2=papers, factorial=paired, effects=list(effects(paired, sync)),
                  figure2=list(architecture(fits, **opts)), pairs=list(contrasts(fits, **opts)),
                  costs=list(costs(fits, **opts)), speed=list(timing(fits)), intervals=list(intervals(fits, **opts)),
                  attribution=attr, freeze=list(freeze_pairs(paired, sync)))
    if centers is not None:
        replay = matched_centers(centers, fits, sync)
        rows = factorial(replay, sync)
        tables["center_scores"] = [dict(dataset=d, block=b, seed=i, model=m,
                                        **{k: r[k] for k in SCORES})
                                   for (d, b, i, m), r in replay.items()]
        tables["center_effects"] = [r for r in effects(rows, sync) if r["metric"] in SCORES]
        tables["center_freeze"] = list(freeze_pairs(rows, sync, replay=True))
    if components is not None:
        tables.update(controls(components, CONTROLS, (821, 822), "component"))
    if confirm is not None:
        tables.update(controls(confirm, ("v17", "fast", "joint"), (841, 842, 843), "confirm"))
    if fast is not None:
        tables.update(fast_check(fast, fits))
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
    parser.add_argument("--fast", type=Path)
    parser.add_argument("--confirm", type=Path)
    parser.add_argument("--centers", type=Path)
    parser.add_argument("--cross", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
