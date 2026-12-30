"""Audit V19 trial logs and compare fits, treating ten starts as one split."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from math import isclose, isfinite, isnan
from operator import itemgetter
from pathlib import Path
from random import Random
from statistics import mean, median, stdev

# Number of samples and classes in the five released matrices.
SHAPES = {"Y": (165, 15), "O": (1440, 20), "AR": (3120, 120),
          "C": (2386, 20), "P27": (2856, 68)}
MAIN = tuple(range(901, 907))
CHECK = MAIN[:3]
MODELS = {"ref": ("semi",), "fast": ("semi",), "final": ("unsup", "semi"),
          "ablate": ("basis", "feature", "shuffled"),
          "sync": ("semi", "fixed_left", "fixed_right", "fixed_both")}
METRICS = ("acc", "nmi", "purity")
SCORES = METRICS + tuple("free_" + m for m in METRICS)
CLOCKS = ("pre_cpu", "fit_cpu", "pre_s", "fit_s", "eval_s")
PAPER = Path(__file__).resolve().parent / "archive" / "paper.csv"
TOL = 1e-12


def require(test, where):
    if not test:
        raise ValueError(f"Inconsistent or missing data in {where}")


def read(path):
    with path.open(newline="", encoding="utf8") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), path)
        for row in reader:
            require(None not in row and None not in row.values(), path)
            yield row


def groups(path, dataset, block, seed):
    data = defaultdict(list)
    for r in read(path):
        block_id = "sync" if "centers" in r else r["block"]
        require((r["dataset"], block_id, int(r["seed"])) ==
                (dataset, block, seed), path)
        data[r["model"]].append(r)
    require(set(data) == set(MODELS[block]), path)
    return data


def score(rows, key):
    require(sorted(int(r["repeat"]) for r in rows) == list(range(1, 11)), key)
    varying = set(SCORES) | {"repeat", "centers"}
    require(all(len({r[k] for r in rows}) == 1 for k in rows[0] if k not in varying), key)
    scores = {}
    for k in SCORES:
        values = [float(r[k]) for r in rows]
        require(all(0 <= x <= 1 for x in values), (key, k))
        scores[k] = mean(values)
    return scores


def trajectory(rows, fit, key):
    path = []
    value, rec = float(fit["initial"]), None
    require(len(rows) == int(fit["steps"]) == 3 and value > 0, key)
    for j, r in enumerate(sorted(rows, key=lambda x: int(x["iteration"])), 1):
        step, before, encoder, after, prior, current, gain = (
            float(r[k]) for k in ("step", "before", "encoder", "after",
                                  "prior_rec", "reconstruction", "rec_gain"))
        # Fit summaries use 12 significant digits. Consecutive traces use 17.
        require(int(r["iteration"]) == j and 0 < step <= 1 and isfinite(before)
                and (isclose(value, before) if j == 1 else value == before)
                and 0 <= current <= after <= encoder <= before
                and 0 <= prior <= before and (rec is None or prior == rec)
                and -1e-8 <= prior*(1-gain) <= encoder + 1e-8, (key, j))
        value, rec = after, current
        path.append(step)
    require(isclose(value, float(fit["loss"])) and isclose(rec, float(fit["reconstruction"]))
            and isclose(value, rec + float(fit["supervision"]))
            and isclose(sum(path), float(fit["step_sum"])), key)
    return tuple(path)


def fit_row(key, rows, traces):
    d, i, b, m = key
    r = rows[0]
    n, k = SHAPES[d]
    supervised = m != "unsup"
    require((int(r["n"]), int(r["classes"]), int(r["q"])) ==
            (n, k, (n+9)//10 if supervised else 0), key)
    require(int(r["rank"]) > 0 and int(r["pre_steps"]) > 0 and r["stop"] in ("budget", "tolerance")
            and 0 < float(r["decay"]) <= 1 and 0 < float(r["damping"]) < float("inf")
            and (0 < float(r["alpha"]) <= 100 if supervised else float(r["alpha"]) == 0)
            and 0 <= float(r["drift"]) < float("inf")
            and float(r["supervision"]) >= 0 and (supervised or float(r["supervision"]) == 0), key)
    for name in ("head_acc", "head_macro", "coverage", "majority"):
        x = float(r[name])
        require(0 <= x <= 1 if supervised else isnan(x), (key, name))
    for name in ("setup_s", "chain_step_sum", "chain_gain"):
        require(0 <= float(r[name]) < float("inf"), (key, name))
    for side in ("left", "right", "both"):
        require(isnan(float(r["reset_"+side])), (key, side))
    times = {k: float(r[k]) for k in CLOCKS}
    require(all(isfinite(x) and x > 0 for x in times.values()), (key, "time"))
    path = trajectory(traces, r, key)
    initial, loss = float(r["initial"]), float(r["loss"])
    return dict(dataset=d, block=b, model=m, seed=i, initial=initial, loss=loss,
                loss_reduction=1-loss/initial, steps=len(path), **times, head_acc=r["head_acc"],
                **score(rows, key)), path


def shared_centers(groups_by_model, d, i, fits):
    n, k = SHAPES[d]
    seen = {}
    for m, rows in groups_by_model.items():
        key = d, i, "sync", m
        fit = fits[key]
        for r in rows:
            ids = tuple(map(int, r["centers"].split()))
            require(len(ids) == len(set(ids)) == k and min(ids) >= 1 and max(ids) <= n
                    and seen.setdefault(int(r["repeat"]), ids) == ids
                    and isclose(float(r["loss"]), fit["loss"]), (key, "centers"))
        yield key, dict(dataset=d, model=m, seed=i, loss=fit["loss"], **score(rows, key))


def seeds(block):
    return CHECK if block in ("ablate", "sync") else MAIN


def audit(root):
    trials, centers = root/"trials", root/"centers"
    expected = {f"{d}_{b}_{i}.csv": (d, b, i) for d in SHAPES for b in MODELS for i in seeds(b)}
    for folder in (trials, trials/"traces", centers):
        names = {p.name for p in folder.glob("*.csv")}
        wanted = {f for f, (_, b, _) in expected.items() if folder != centers or b == "sync"}
        require(names == wanted, (folder, sorted(names ^ wanted)))
    fits, shared, masks, starts = {}, {}, {}, {}
    for file, (d, b, i) in expected.items():
        data = groups(trials/file, d, b, i)
        trace = groups(trials/"traces"/file, d, b, i)
        paths = set()
        for m in MODELS[b]:
            key = d, i, b, m
            fits[key], path = fit_row(key, data[m], trace[m])
            row = data[m][0]
            if m != "unsup":
                mask = float(row["majority"]), float(row["coverage"])
                require(masks.setdefault((d, i), mask) == mask, (key, "label split"))
            if m == "semi" or b == "sync":
                # The three solvers and all freezes share the calibrated starting point.
                first = min(trace[m], key=lambda r: int(r["iteration"]))
                start = tuple(float(row[k]) for k in ("rank", "alpha", "decay", "damping", "pre_steps"))
                start += (float(first["before"]), float(first["prior_rec"]), fits[key]["initial"])
                require(starts.setdefault((d, i), start) == start, (key, "initial losses"))
            paths.add(path)
        if b == "sync":
            require(len(paths) == 1, (file, "matched steps"))
            shared.update(shared_centers(groups(centers/file, d, b, i), d, i, fits))
    return fits, shared


@lru_cache(maxsize=4)
def draws(groups, size, repeats):
    """Resample whole splits within each fixed dataset, sharing draws across metrics."""
    rng = Random(190901)
    return [itemgetter(*(d*size + rng.randrange(size) for d in range(groups) for _ in range(size)))
            for _ in range(repeats)]


def compare(dataset, control, metric, full, ref, size, repeats=5000):
    delta = [x-y for x, y in zip(full, ref)]
    n = len(delta)
    take = draws(n//size, size, repeats)
    boot = sorted(sum(pick(delta))/n for pick in take)
    tail = repeats//40
    return dict(dataset=dataset, control=control, metric=metric, trials=n,
                full=mean(full), reference=mean(ref), delta=mean(delta),
                wins=sum(x > TOL for x in delta), ties=sum(abs(x) <= TOL for x in delta),
                low=boot[tail], high=boot[-1-tail], resamples=repeats)


def timing(d, control, full, ref):
    result = dict(dataset=d, control=control, trials=len(full))
    for unit, suffix in (("cpu", "cpu"), ("wall", "s")):
        fit, pre = "fit_"+suffix, "pre_"+suffix
        result["speed_"+unit] = median((b[fit]+b[pre])/(a[fit]+a[pre]) for a, b in zip(full, ref))
        result["fit_speed_"+unit] = median(b[fit]/a[fit] for a, b in zip(full, ref))
    return result


def comparisons(fits, shared, repeats=5000):
    tables = dict(fits=list(fits.values()), centers=list(shared.values()), means=[], pairs=[],
                  speed=[], freeze=[], table2=[], figure2=[])
    targets = {(r["dataset"], r["variant"]): r for r in read(PAPER)}
    for d in (*SHAPES, "all"):
        def select(block, model, indices, source=fits):
            return [source[x, i, block, model] for x in SHAPES if d in (x, "all") for i in indices]

        for b, names in MODELS.items():
            for m in names:
                rows = select(b, m, seeds(b))
                scores = {k: mean(r[k] for r in rows) for k in SCORES}
                tables["means"].append(dict(dataset=d, block=b, model=m, trials=len(rows), **scores))
                if d != "all" and b == "final":
                    for k in METRICS:
                        target = float(targets[d, m][k])
                        values = [r[k] for r in rows]
                        gap = scores[k]-target
                        tables["table2"].append(dict(dataset=d, model=m, metric=k, mean=scores[k],
                            sd=stdev(values), target=target, gap=gap, meets=int(gap >= -TOL),
                            count=sum(x >= target-TOL for x in values), seeds=len(rows)))

        for control, b, m in (("ref", "ref", "semi"), ("fast", "fast", "semi"),
                              ("unsup", "final", "unsup"), ("shuffled", "ablate", "shuffled")):
            full = select("final", "semi", seeds(b))
            ref = select(b, m, seeds(b))
            if control in ("ref", "fast"):
                tables["speed"].append(timing(d, control, full, ref))
            for k in SCORES:
                tables["pairs"].append(compare(d, control, k, [r[k] for r in full],
                                               [r[k] for r in ref], len(seeds(b)), repeats))

        for mode, data in (("independent", fits), ("shared", shared)):
            for k in SCORES + (("loss_reduction",) if mode == "independent" else ()):
                rows = {m: [r[k] for r in select("sync", m, CHECK, data)] for m in MODELS["sync"]}
                full = rows.pop("semi")
                rows["stronger"] = list(map(max, rows["fixed_left"], rows["fixed_right"]))
                for control, ref in rows.items():
                    result = compare(d, control, k, full, ref, len(CHECK), repeats)
                    tables["freeze"].append(dict(centers=mode, **result))

        if d != "all":
            for k in METRICS:
                a, b, c = [[r[k] for r in select(block, model, CHECK)] for block, model in
                           (("final", "semi"), ("ablate", "basis"), ("ablate", "feature"))]
                gap = mean(a)-max(mean(b), mean(c))
                tables["figure2"].append(dict(dataset=d, metric=k, full=mean(a), basis=mean(b),
                    feature=mean(c), margin=gap, above_both=int(gap > TOL),
                    plotted=int(d in ("O", "Y", "P27") and k != "acc"),
                    wins=sum(x > max(y, z)+TOL for x, y, z in zip(a, b, c)), trials=len(a)))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = comparisons(*audit(args.root))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.out/(name+".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(tables['fits'])} fits and {len(tables['centers'])} shared-center evaluations.")
    print("Table 2 means reached", sum(r["meets"] for r in tables["table2"]), "of 30.")
    print("Figure 2 contrasts won", sum(r["above_both"] for r in tables["figure2"] if r["plotted"]), "of 6.")


if __name__ == "__main__":
    main()
