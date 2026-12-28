"""Summarize check_default and coil_stability separately from the main suite."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from v6_summary import METRICS, SCORES, SHAPES, read, write


def groups(path, dataset, models, seeds, alpha, cap):
    expected = {(m, s) for m in models for s in seeds}
    data = defaultdict(list)
    for row in read(path):
        model, seed = row["model"], int(row["seed"])
        if row["dataset"] != dataset or (model, seed) not in expected:
            raise ValueError(f"Unexpected dataset, model or seed in {path}")
        supervised = model in ("fast", "semi")
        if int(row["alpha"]) != (alpha if supervised else 0):
            raise ValueError(f"Wrong supervision in {path}")
        if any(not 0 <= float(row[k]) <= 1 for k in SCORES):
            raise ValueError(f"Invalid score in {path}")
        if model not in ("pre", "seed"):
            steps, loss = int(row["steps"]), float(row["loss"])
            start = float(row.get("loss0", "inf"))
            if not (0 <= steps <= cap and math.isfinite(loss) and 0 <= loss <= start):
                raise ValueError(f"Invalid fit in {path}")
        data[model, seed].append(row)
    if set(data) != expected:
        raise ValueError(f"Incomplete set of models or seeds in {path}")
    for key, rows in data.items():
        if sorted(int(row["repeat"]) for row in rows) != list(range(1, 11)):
            raise ValueError(f"Missing or repeated k-means starts for {key}")
        for name in set(rows[0]).difference(SCORES, {"repeat"}):
            if len({r[name] for r in rows}) != 1:
                raise ValueError(f"Inconsistent {name} for {key}")
    return {key: {k: mean(float(x[k]) for x in rows) for k in SCORES}
            for key, rows in data.items()}


def summarize(folder):
    targets = {(r["dataset"], r["variant"]): r for r in read(Path(__file__).with_name("paper.csv"))}
    rows = []
    for d in SHAPES:
        data = groups(folder / (d + ".csv"), d, ["pre", "unsup", "semi"], [1], 100, 300)
        for m in ("pre", "unsup", "semi"):
            for k in METRICS:
                value = data[m, 1][k]
                ref = float(targets[d, m][k]) if m != "pre" else None
                rows.append(dict(dataset=d, model=m, metric=k, value=value, target=ref,
                                 meets=int(value >= ref) if ref is not None else None))
    seeds = range(31, 51)
    models = ["seed", "fast_free", "fast"]
    data = groups(folder / "coil_stability.csv", "O", models, seeds, 10, 4)
    stability = []
    for m in models:
        for k in METRICS:
            values = [data[m, i][k] for i in seeds]
            variant = "semi" if m == "fast" else "unsup"
            target = float(targets["O", variant][k]) if m != "seed" else None
            delta = [data["fast", i][k] - data[m, i][k] for i in seeds]
            stability.append(dict(model=m, metric=k, mean=mean(values), sd=stdev(values),
                                  target=target, meets=sum(x >= target for x in values)
                                  if target is not None else None, seeds=len(values),
                                  fast_minus_model=mean(delta), fast_wins=sum(x > 1e-10 for x in delta)))
    write(folder / "long_summary.csv", rows)
    write(folder / "coil_summary.csv", stability)
    print("Random start, seed 1:", sum(x["meets"] for x in rows if x["model"] != "pre"), "/ 30")
    for row in stability:
        if row["metric"] == "acc":
            print(row["model"], "COIL20 ACC", round(row["mean"], 6), "SD", round(row["sd"], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
