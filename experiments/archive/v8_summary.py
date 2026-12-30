"""Validate V8 runs and report paired contrasts and factorial effects."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev

from v6_summary import METRICS, SCORES, SHAPES, read, write

DEV, NEW = tuple(range(141, 147)), tuple(range(161, 167))
FACTOR = "semi fixed_left fixed_right fixed_both"
MODELS = FACTOR + " collapsed feature basis shallow deep"
BLOCKS = {
    "joint": (NEW, "pre start unsup semi shuffled"),
    "factor": (NEW, MODELS),
    "raw": (NEW[:3], "unsup semi"),
    "control": (NEW, "unsup semi"),
    "main": (DEV, "pre start unsup semi shuffled"),
    "paired": (DEV[:3], MODELS),
    "coupled": (DEV[:3], FACTOR),
    "cold": (DEV[:3], "unsup semi"),
    "graph": (DEV[:3], "seed unsup semi"),
    "sensitivity": (DEV[:3], "no_balance standard twice"),
}
FROZEN = {"seed", "pre", "start"}
TIMES = ("setup_s", "pre_s", "pre_cpu", "fit_s", "fit_cpu", "eval_s")


def validate(key, rows, *, config=None, max_pre=None, max_steps=None):
    d, block, i, model = key
    p, n, k = SHAPES[d]
    if sorted(int(r["repeat"]) for r in rows) != list(range(1, 11)):
        raise ValueError(f"Expected all ten starts exactly once for {key}")
    fixed = {k: v for k, v in rows[0].items() if k not in SCORES + ("repeat",)}
    for r in rows:
        if any(r[k] != v for k, v in fixed.items()):
            raise ValueError(f"Inconsistent metadata in {key}")
        for prefix in ("", "free_"):
            a, b, c = [float(r[prefix+x]) for x in METRICS]
            if not (0 <= a <= c+1e-10 and 0 <= b <= 1 and 0 <= c <= 1):
                raise ValueError(f"Invalid scores in {key}")
    decay = .5 if d == "AR" else .3
    rank = math.ceil(min(n, p)*decay)
    if model != "basis":
        rank = math.ceil(rank*decay)
    supervised = model not in FROZEN and model != "unsup"
    legacy = block in ("cold", "control", "graph")
    damping = 0 if legacy else (3 if d == "O" else .1)
    expected = dict(n=n, classes=k, q=math.ceil(.1*n) if supervised else 0,
                    alpha=10 if supervised else 0, decay=decay, rank=rank, damping=damping)
    if config is not None:
        expected.update(config)
    if any(float(fixed[k]) != v for k, v in expected.items()):
        raise ValueError(f"Incorrect input, rank or configuration in {key}")
    if any(not 0 <= float(fixed[t]) < math.inf for t in TIMES):
        raise ValueError(f"Invalid clock in {key}")
    cap = 120 if block in ("control", "cold") else 32 if legacy else 13
    if max_pre is not None:
        cap = max_pre
    if not 0 < int(fixed["pre_steps"]) <= cap:
        raise ValueError(f"Invalid pretraining budget for {key}")
    if block != "graph" and float(fixed["setup_s"]) != 0:
        raise ValueError(f"Unexpected initializer for {key}")
    if model not in FROZEN:
        a, b, c, e, gain = [float(fixed[k]) for k in
                            ("initial", "loss", "reconstruction", "supervision", "chain_gain")]
        if not (0 <= b <= a < math.inf and min(c, e, gain) >= 0 and (supervised or e == 0)
                and math.isclose(c+e, b, rel_tol=1e-9) and gain <= a-b+1e-8*max(1, a)):
            raise ValueError(f"Invalid objective accounting for {key}")
        if max_steps is None:
            max_steps = 8 if model == "twice" else 4
        if not 0 < int(fixed["steps"]) <= max_steps:
            raise ValueError(f"Invalid refinement budget in {key}")
        if not all(0 <= float(fixed[k]) < math.inf for k in ("drift", "step_sum", "chain_step_sum")):
            raise ValueError(f"Invalid step diagnostics for {key}")
        if supervised and not 0 <= float(fixed["head_acc"]) <= 1:
            raise ValueError(f"Invalid held-out head accuracy for {key}")
        if block in ("joint", "main") and model in ("semi", "unsup"):
            for side in ("left", "right", "both"):
                if not 0 <= float(fixed["reset_"+side]) < math.inf:
                    raise ValueError(f"Invalid restoration test for {key}")
    return dict(fixed, **{k: mean(float(r[k]) for r in rows) for k in SCORES})


def load(folder, *, blocks=None, validator=validate):
    if blocks is None:
        blocks = BLOCKS
    fits = {}
    for d in SHAPES:
        for block, (seeds, models) in blocks.items():
            for i in seeds:
                path = folder/f"{d}_{block}_{i:03}.csv"
                records = defaultdict(list)
                for row in read(path):
                    if (row["dataset"], row["block"], int(row["seed"])) != (d, block, i):
                        raise ValueError(f"Incorrect split in {path}")
                    records[row["model"]].append(row)
                if set(records) != set(models.split()):
                    raise ValueError(f"Missing or unexpected models in {path}")
                for model in models.split():
                    key = (d, block, i, model)
                    fits[key] = validator(key, records[model])
    return fits


def table2(fits, profiles=None):
    refs = read(Path(__file__).with_name("paper.csv"))
    rows = []
    if profiles is None:
        profiles = {b: (b, seeds) for b, (seeds, models) in BLOCKS.items() if "unsup" in models.split()}
        profiles.update(joint_first=("joint", NEW[:3]), joint_extra=("joint", NEW[3:]),
                        split_first=("main", DEV[:3]))
    for profile, (b, seeds) in profiles.items():
        for ref in refs:
            d, m = ref["dataset"], ref["variant"]
            group = [fits[d, b, i, m] for i in seeds]
            for k in METRICS:
                xs = [r[k] for r in group]
                target = float(ref[k])
                rows.append(dict(profile=profile, dataset=d, model=m, metric=k, mean=mean(xs),
                                 sd=stdev(xs), target=target, gap=mean(xs)-target,
                                 meets=int(mean(xs) >= target), count=sum(x >= target for x in xs),
                                 seeds=len(xs), free_mean=mean(r["free_"+k] for r in group)))
    return rows


def pair_rows(fits):
    pairs = []
    for (d, b, i, m), a in fits.items():
        controls = []
        if b in ("factor", "paired", "coupled") and m == "semi":
            controls += [(b, x) for x in BLOCKS[b][1].split()[1:]]
        if b in ("joint", "main") and m in ("semi", "unsup"):
            controls += [(b, "start"), (b, "pre")]
            if m == "semi":
                controls += [(b, "shuffled"), (b, "unsup")]
            if b == "joint":
                controls.append(("control", m))
                if i in NEW[:3]:
                    controls.append(("raw", m))
            if b == "main" and i in DEV[:3]:
                controls += [("cold", m), ("graph", m)]
                if m == "semi":
                    controls += [("coupled", m)] + [("sensitivity", x) for x in
                                                    ("no_balance", "standard", "twice")]
        for ref, name in controls:
            c = fits[d, ref, i, name]
            if name.startswith("fixed_") or name == "collapsed" or ref == "coupled" or name == "twice":
                if c["rank"] != a["rank"] or c["initial"] != a["initial"]:
                    raise ValueError(f"Unmatched starting objective in {d} {b} {i} {name}")
            head = drop = ratio = ""
            if int(a["q"]) and int(c["q"]):
                head = float(a["head_acc"])-float(c["head_acc"])
            if name not in FROZEN and name != "shuffled" and a["alpha"] == c["alpha"]:
                drop = 1-float(a["loss"])/float(c["loss"])
                ratio = (float(c["pre_cpu"])+float(c["fit_cpu"])) / (float(a["pre_cpu"])+float(a["fit_cpu"]))
            pairs.append(dict(dataset=d, block=b, seed=i, model=m, reference=ref, control=name,
                              **{k: a[k]-c[k] for k in SCORES}, head_acc=head,
                              relative_loss_drop=drop, cpu_ratio_excluding_graph=ratio))
    return pairs


def factorial(fits, blocks=None):
    # A = both trained, B = right only, C = left only, D = neither.
    # Positive values consistently favor training. Compare the training
    # objective as minus loss divided by the shared starting objective.
    rows = []
    if blocks is None:
        blocks = {b: BLOCKS[b][0] for b in ("factor", "paired", "coupled")}
    for b, seeds in blocks.items():
        for d in SHAPES:
            for i in seeds:
                refs = [fits[d, b, i, name] for name in FACTOR.split()]
                initial = float(refs[0]["initial"])
                if any(float(x["initial"]) != initial for x in refs):
                    raise ValueError(f"Unequal initial losses for {d} {b} {i}")
                for k in SCORES + ("head_acc", "loss_reduction"):
                    if k == "loss_reduction":
                        a, x, y, z = [1-float(r["loss"])/initial for r in refs]
                    else:
                        a, x, y, z = [float(r[k]) for r in refs]
                    rows.append(dict(dataset=d, block=b, seed=i, metric=k, full=a, right_only=x,
                                     left_only=y, neither=z, add_left=a-x, add_right=a-y,
                                     both_minus_neither=a-z, interaction=a-x-y+z,
                                     beats_both_singles=int(a > max(x, y)+1e-12)))
    return rows


def replay(fits):
    checks = []
    for b, subset in (("main", "paired"), ("joint", "factor")):
        for d in SHAPES:
            for i in BLOCKS[subset][0]:
                a, c = [fits[d, t, i, "semi"] for t in (b, subset)]
                keys = SCORES + ("loss", "initial", "head_acc", "drift")
                err = max(abs(float(a[k])-float(c[k])) for k in keys)
                checks.append(dict(dataset=d, seed=i, first=b, repeat=subset, max_difference=err))
    return checks


def held_rows(folder, seeds=NEW):
    results = []
    for d, (p, n, _) in SHAPES.items():
        groups = defaultdict(dict)
        for x in read(folder/(d+".csv")):
            seed, model = int(x["seed"]), x["model"]
            if x["dataset"] != d or seed not in seeds or model in groups[seed]:
                raise ValueError(f"Bad held-out row in {d} {seed} {model}")
            groups[seed][model] = x
        for seed in seeds:
            g = groups[seed]
            if set(g) != set(FACTOR.split()):
                raise ValueError(f"Incomplete held-out comparison for {d} {seed}")
            a = g["semi"]
            for name, r in g.items():
                for k in ("hidden", "observed_labels", "initial", "mean_fill_rmse"):
                    if a[k] != r[k]:
                        raise ValueError(f"Unpaired {k} for {d} {seed}")
                if not (0 < int(r["hidden"]) < p*n and int(r["observed_labels"]) == math.ceil(.1*n)
                        and 0 <= float(r["loss"]) <= float(r["initial"]) < math.inf
                        and 0 <= float(r["hidden_mae"]) <= float(r["hidden_rmse"]) < math.inf
                        and 0 <= float(r["mean_fill_rmse"]) < math.inf):
                    raise ValueError(f"Invalid held-out values for {d} {seed}")
                if name == "semi":
                    continue
                results.append(dict(dataset=d, seed=seed, control=name, hidden=int(a["hidden"]),
                                    full_rmse=float(a["hidden_rmse"]), control_rmse=float(r["hidden_rmse"]),
                                    fill_rmse=float(a["mean_fill_rmse"]),
                                    rmse_drop=float(r["hidden_rmse"])-float(a["hidden_rmse"]),
                                    mae_drop=float(r["hidden_mae"])-float(a["hidden_mae"])))
    return results


def summarize(folder, out, held=None):
    fits = load(folder)
    scores, pairs, effects, checks = table2(fits), pair_rows(fits), factorial(fits), replay(fits)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("fits", list(fits.values())), ("table2", scores), ("pairs", pairs),
                       ("factorial", effects), ("replication", checks)):
        write(out/(name+".csv"), rows)
    if held is not None:
        write(out/"hidden.csv", held_rows(held))
    print(len(fits), "groups of ten starts")
    for p in dict.fromkeys(r["profile"] for r in scores):
        group = [r for r in scores if r["profile"] == p]
        print(p, sum(r["meets"] for r in group), "/", len(group), "by seed",
              sum(r["count"] for r in group), "/", sum(r["seeds"] for r in group))
    print("Max absolute replay difference", max(r["max_difference"] for r in checks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, default=Path("v8_results"))
    cli.add_argument("--held", type=Path, help="Optional v8_holdout CSV directory")
    args = cli.parse_args()
    summarize(args.folder, args.out, args.held)
