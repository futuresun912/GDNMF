"""Check matched V9/V10 timing replays and summarize paired CPU measurements."""
import math
from pathlib import Path
from statistics import median

from v6_summary import SHAPES, read

SEEDS = range(201, 207)
MODELS = ("unsup", "semi")
BLOCKS = {9: "control", 10: "joint"}


def _replays(path, dataset, fits):
    data = read(path)
    pairs = {(int(r["seed"]), int(r["version"]), r["model"]): r for r in data}
    expected = {(i, v, m) for i in SEEDS for v in BLOCKS for m in MODELS}
    if len(data) != len(expected) or pairs.keys() != expected:
        raise ValueError(f"Missing, duplicate or unexpected timing trials in {dataset}")
    for t, seed in enumerate(SEEDS):
        for v, block in BLOCKS.items():
            pre = pairs[seed, v, "unsup"]
            for model in MODELS:
                r = pairs[seed, v, model]
                fit = fits[dataset, block, seed, model]
                if (r["dataset"] != dataset or int(r["order"]) != 1 + (t + v - 9) % 2
                        or any(r[k] != fit[k] for k in ("initial", "loss"))
                        or any(r[k] != pre[k] for k in ("pre_cpu", "pre_s"))
                        or any(not 0 < float(r[k]) < math.inf
                               for k in ("pre_cpu", "pre_s", "fit_cpu", "fit_s"))):
                    raise ValueError(f"Unmatched timing replay in {dataset} {seed} {block} {model}")
    return pairs


def timing_rows(folder, fits):
    """Return one row per dataset and model, with medians over six seeds.

    Each standalone total includes one pretraining plus that model's fit.
    Ratios are medians of paired V9/V10 timings. Faster counts CPU wins.
    """
    rows = []
    for d in SHAPES:
        pairs = _replays(Path(folder) / (d + ".csv"), d, fits)
        for m in MODELS:
            row = dict(dataset=d, model=m, pairs=len(SEEDS))
            times = {}
            for v in BLOCKS:
                runs = [pairs[i, v, m] for i in SEEDS]
                times[v] = {
                    "pre": [float(r["pre_cpu"]) for r in runs],
                    "fit": [float(r["fit_cpu"]) for r in runs],
                    "total": [float(r["pre_cpu"]) + float(r["fit_cpu"]) for r in runs],
                    "wall": [float(r["pre_s"]) + float(r["fit_s"]) for r in runs],
                }
            for phase, ratio in (("pre", "pre_ratio"), ("fit", "fit_ratio"),
                                 ("total", "cpu_ratio"), ("wall", "wall_ratio")):
                old, new = times[9][phase], times[10][phase]
                if phase != "wall":
                    row[f"v9_{phase}_cpu"] = median(old)
                    row[f"v10_{phase}_cpu"] = median(new)
                row[ratio] = median(a / b for a, b in zip(old, new))
            row["faster"] = sum(a > b for a, b in zip(times[9]["total"], times[10]["total"]))
            rows.append(row)
    return rows
