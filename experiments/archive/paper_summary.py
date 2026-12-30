"""Validate a complete run_paper output and compare to published point values.

Python 3.8+, standard library only. Each fit is scored ten times, then fits
are weighted equally. A k-means restart is not an independent training run.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

# Features, samples, classes (Table 1).
SHAPES = {"Y": (1024, 165, 15), "O": (1024, 1440, 20), "AR": (560, 3120, 120),
          "C": (928, 2386, 20), "P27": (1024, 2856, 68)}
MODELS = {
    "paper": "pre unsup semi", "scale": "pre unsup semi", "warm_raw": "seed pre unsup semi",
    "raw_short": "pre unsup semi", "alpha_demo": "semi",
    "warm": "seed pre unsup semi", "warm_check": "basis feature shallow deep unsup layer1",
    "structure": "semi basis feature shallow deep d1 d3 d4 d5 unsup layer1",
    "ratios": "semi", "warm_ratios": "semi", "subset": "semi shallow deep",
}
R2 = {10: (.8283, .7669), 20: (.8399, .8059), 30: (.8498, .8188), 40: (.8464, .8256)}
METRICS = ("acc", "nmi", "purity")
SCORES = METRICS + tuple("free_" + m for m in METRICS)
KEY = ("dataset", "study", "model", "seed", "classes", "budget")


def expected():
    for dataset, (_, _, k) in SHAPES.items():
        for study, models in MODELS.items():
            if study in ("structure", "warm_check") and dataset not in ("Y", "O", "P27"):
                continue
            if study in ("ratios", "warm_ratios", "subset") and dataset != "P27":
                continue
            for seed in (range(1, 4) if study in ("warm", "alpha_demo", "warm_raw") else [1]):
                for classes in (range(10, 61, 10) if study == "subset" else [k]):
                    for budget in (R2 if study.endswith("ratios") else [10]):
                        for model in models.split():
                            yield (dataset, study, model, seed, classes, budget)


def key(row):
    return tuple(row[c] if c in KEY[:3] else int(row[c]) for c in KEY)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def check_fit(group, rows):
    dataset, study, model, _, k, budget = group
    if sorted(int(row["repeat"]) for row in rows) != list(range(1, 11)):
        raise ValueError(f"Missing or duplicate k-means restarts for {group}")
    f = {c: v for c, v in rows[0].items() if c not in SCORES + ("repeat",)}
    for row in rows:
        if any(row[c] != v for c, v in f.items()):
            raise ValueError(f"Fit metadata changed within {group}")
        for prefix in ("", "free_"):
            a, b, c = (float(row[prefix + m]) for m in METRICS)
            if not (0 <= a <= c+1e-10 and c <= 1+1e-10 and -1e-10 <= b <= 1+1e-10):
                raise ValueError(f"Invalid scores for {group}")
    p, n, _ = SHAPES[dataset]
    if study == "subset":
        n = 42*k
    plain = study in ("paper", "structure", "ratios", "subset")
    rate = .5 if not plain and study not in ("warm_raw", "raw_short") and dataset in ("AR", "Y") else .3
    supervised = model not in ("unsup", "seed", "pre", "layer1")
    alpha = (.1 if study == "alpha_demo" else 100) if supervised else 0
    depth = int(model[1]) if model in ("d1", "d3", "d4", "d5") else 2
    left = 1 if model == "feature" else depth
    right = 1 if model == "basis" else depth
    rank = min(p, n)
    for _ in range(1 if model == "layer1" else right):
        rank = math.ceil(rank*rate)
    cap = 300 if study == "paper" else 12 if plain else 8
    if model in ("seed", "pre"):
        cap = 0
    fields = dict(n=n, left=left, right=right, rank=rank, decay=rate, alpha=alpha,
                  q=math.ceil(n*budget/100) if supervised else 0, fit_cap=cap,
                  pre_cap=40 if study == "subset" else 300 if plain else 8)
    for c, value in fields.items():
        if float(f[c]) != value:
            raise ValueError(f"{group} has {c}={f[c]}, expected {value}")
    if not 0 <= int(f["fit_steps"]) <= cap:
        raise ValueError(f"Unexpected step count in {group}")
    if cap:
        for t in ("0", "1"):
            value, recon, label = (float(f[c+t]) for c in ("loss", "recon", "super"))
            if not (math.isfinite(value) and min(recon, label) >= 0 and
                    math.isclose(value, recon+label, rel_tol=1e-9) and (alpha or label == 0)):
                raise ValueError(f"Invalid loss for {group}")
        if float(f["loss1"]) > float(f["loss0"]):
            raise ValueError(f"Loss increased for {group}")
    for c in SCORES:
        f[c] = mean(float(row[c]) for row in rows)
    return f


def paired(fits):
    """Equal-split differences, including negative and zero effects."""
    rows = []

    def compare(group, ref, effect):
        a, b = fits[group], fits[ref]
        gap = {m: a[m]-b[m] for m in SCORES}
        rows.append(dict(dataset=group[0], study=group[1], model=group[2],
                         control_study=ref[1], control=ref[2], seed=group[3],
                         classes=group[4], budget=group[5], effect=effect, **gap))

    for group in fits:
        d, study, model, seed, k, budget = group

        def other(name, variant):
            return d, name, variant, seed, k, budget

        if study in ("structure", "warm_check") and model in (
                "basis", "feature", "deep", "shallow", "d1", "d3", "d4", "d5"):
            full = "warm" if study == "warm_check" else study
            compare(other(full, "semi"), group, "architecture")
        if study == "subset" and model in ("deep", "shallow"):
            compare(other(study, "semi"), group, "architecture")
        if model == "layer1":
            compare(other(study, "unsup"), group, "last_minus_first")
        if model == "semi" and other(study, "unsup") in fits:
            compare(group, other(study, "unsup"), "supervision")
        if study == "alpha_demo":
            compare(group, other("warm", "semi"), "alpha_0.1_minus_100")
        if study in ("warm", "warm_raw") and model in ("semi", "unsup"):
            compare(group, other(study, "seed"), "final_minus_seed")
            if seed == 1:
                control = "scale" if study == "warm" else "raw_short"
                compare(group, other(control, model), "initialization")
    return rows


def summarize(folder, out):
    groups = defaultdict(list)
    wanted = list(expected())
    for dataset, study in sorted({g[:2] for g in wanted}):
        path = folder / f"{dataset}_{study}.csv"
        for row in read(path):
            group = key(row)
            if group[:2] != (dataset, study):
                raise ValueError(f"Wrong source for {group} in {path}")
            groups[group].append(row)
    if set(groups) != set(wanted):
        raise ValueError(f"Missing or unexpected groups: {set(wanted) ^ set(groups)}")
    fits = {g: check_fit(g, groups[g]) for g in wanted}
    comparisons = []
    for ref in read(Path(__file__).with_name("paper.csv")):
        d, model = ref["dataset"], ref["variant"]
        for study in ("paper", "warm", "scale", "alpha_demo", "warm_raw", "raw_short"):
            runs = [r for g, r in fits.items() if g[:3] == (d, study, model)]
            if not runs:
                continue
            for metric in METRICS:
                xs = [r[metric] for r in runs]
                value, target = mean(xs), float(ref[metric])
                baseline = float(ref["competitor_"+metric])
                comparisons.append(dict(dataset=d, study=study, model=model, metric=metric,
                    seeds=len(xs), score=value, seed_sd=stdev(xs) if len(xs)>1 else "",
                    target=target, gap=value-target, meets=int(value >= target),
                    seeds_meeting=sum(x >= target for x in xs), competitor=baseline,
                    competitor_gap=value-baseline, unlabeled=mean(r["free_"+metric] for r in runs)))
    ratios = []
    for study in ("ratios", "warm_ratios"):
        for rate, (gd, sg) in R2.items():
            v = fits["P27", study, "semi", 1, 68, rate]["nmi"]
            ratios.append(dict(study=study, percent=rate, nmi=v, R2_gd=gd, R2_sg=sg,
                               gap_gd=v-gd, gap_sg=v-sg))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "fits.csv", list(fits.values()))
    write(out / "table2.csv", comparisons)
    write(out / "pairs.csv", paired(fits))
    write(out / "r2.csv", ratios)
    print(f"{len(fits)} groups, {len(fits)*10} k-means runs")
    for study in ("paper", "warm", "scale", "alpha_demo", "warm_raw", "raw_short"):
        rows = [r for r in comparisons if r["study"] == study]
        print(f"{study}: {sum(r['meets'] for r in rows)}/{len(rows)} point targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("paper_results"))
    args = parser.parse_args()
    summarize(args.folder, args.out)
