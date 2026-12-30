"""Check matched adjacent-version timing replays and summarize paired CPU measurements."""
import math
from pathlib import Path
from statistics import median

from v6_summary import SHAPES, read

SEEDS = range(201, 207)
MODELS = ("unsup", "semi")


def _replays(path, dataset, fits, seeds, version):
    blocks = {version-1: "control", version: "joint"}
    data = read(path)
    pairs = {(int(r["seed"]), int(r["version"]), r["model"]): r for r in data}
    def models(v):
        return MODELS + ("short_unsup", "short_semi") if version >= 11 and v == version else MODELS
    expected = {(i, v, m) for i in seeds for v in blocks for m in models(v)}
    if len(data) != len(expected) or pairs.keys() != expected:
        raise ValueError(f"Missing, duplicate or unexpected timing trials in {dataset}")
    for t, seed in enumerate(seeds):
        for v, block in blocks.items():
            pre = pairs[seed, v, "unsup"]
            for model in models(v):
                r = pairs[seed, v, model]
                if model.startswith("short_"):
                    fit = fits[dataset, "short", seed, model[6:]]
                else:
                    fit = fits[dataset, block, seed, model]
                if (r["dataset"] != dataset or int(r["order"]) != 1 + (t + v - version + 1) % 2
                        or any(r[k] != fit[k] for k in ("initial", "loss"))
                        or any(r[k] != pre[k] for k in ("pre_cpu", "pre_s"))
                        or any(not 0 < float(r[k]) < math.inf
                               for k in ("pre_cpu", "pre_s", "fit_cpu", "fit_s"))):
                    raise ValueError(f"Unmatched timing replay in {dataset} {seed} {block} {model}")
    return pairs


def timing_rows(folder, fits, seeds=SEEDS, version=10):
    """Return one row per dataset and model, with medians over six seeds.

    Each standalone total includes one pretraining plus that model's fit.
    Ratios are medians of paired adjacent-version timings. Faster counts CPU wins.
    """
    rows = []
    old_v, new_v = version-1, version
    for d in SHAPES:
        pairs = _replays(Path(folder) / (d + ".csv"), d, fits, seeds, version)
        for m in MODELS:
            row = dict(dataset=d, model=m, pairs=len(seeds))
            times = {}
            for v in (old_v, new_v):
                runs = [pairs[i, v, m] for i in seeds]
                times[v] = {
                    "pre": [float(r["pre_cpu"]) for r in runs],
                    "fit": [float(r["fit_cpu"]) for r in runs],
                    "total": [float(r["pre_cpu"]) + float(r["fit_cpu"]) for r in runs],
                    "wall": [float(r["pre_s"]) + float(r["fit_s"]) for r in runs],
                }
            for phase, ratio in (("pre", "pre_ratio"), ("fit", "fit_ratio"),
                                 ("total", "cpu_ratio"), ("wall", "wall_ratio")):
                old, new = times[old_v][phase], times[new_v][phase]
                if phase != "wall":
                    row[f"v{old_v}_{phase}_cpu"] = median(old)
                    row[f"v{new_v}_{phase}_cpu"] = median(new)
                row[ratio] = median(a / b for a, b in zip(old, new))
            row["faster"] = sum(a > b for a, b in zip(times[old_v]["total"], times[new_v]["total"]))
            if version >= 11:
                short = [pairs[i, version, "short_" + m] for i in seeds]
                total = [float(r["pre_cpu"]) + float(r["fit_cpu"]) for r in short]
                row["short_cpu"] = median(total)
                row["joint_to_short"] = median(a/b for a, b in zip(times[new_v]["total"], total))
                row["control_to_short"] = median(a/b for a, b in zip(times[old_v]["total"], total))
            rows.append(row)
    return rows
