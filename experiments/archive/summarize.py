"""Check and summarize a complete run, or verify the archived combined CSV."""
from argparse import ArgumentParser
from pathlib import Path
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["acc", "nmi", "purity"]
START = ["start_" + m for m in METRICS]
FREE = ["unlab_" + m for m in METRICS]
PARTS = {
    "main": (5, ["unsup", "semi"]),
    "control": (3, ["random0", "random10", "no_diffusion"]),
    "ablation": (3, ["basis_only", "feature_only", "linear_only", "deep_only"]),
    "depth": (1, ["depth1", "depth2", "depth3", "depth4", "depth5"]),
}
DIMS = {"O": (1440, 20), "C": (2386, 20), "Y": (165, 15),
        "AR": (3120, 120), "P27": (2856, 68)}
KEY = ["dataset", "part", "variant", "seed"]


def load(directory):
    expected = set()
    files = []
    for code in DIMS:
        for part, (count, variants) in PARTS.items():
            if code in ("C", "AR") and part in ("ablation", "depth"):
                continue
            files.append(f"{code}_{part}.csv")
            for v in variants:
                for seed in range(1, count + 1):
                    expected.add((code, part, v, seed))
    if directory.is_file():
        d = pd.read_csv(directory)
    else:
        d = pd.concat([pd.read_csv(directory / f) for f in files], ignore_index=True)
    groups = d.groupby(KEY)
    if set(groups.groups) != expected:
        raise ValueError("Incomplete or unexpected set of fits")
    for (code, _, v, _), rows in groups:
        n, k = DIMS[code]
        q = 0 if v in ("unsup", "random0") else math.ceil(n / 10)
        if (sorted(rows["repeat"]) != list(range(1, 11)) or (rows.n != n).any()
                or (rows.classes != k).any() or (rows.q != q).any()):
            raise ValueError("Incorrect size, label budget or repeats")
        for prefix in ["", "unlab_"] + ([] if v.startswith("random") else ["start_"]):
            a = rows[[prefix + m for m in METRICS]].to_numpy()
            if not np.all((a >= 0) & (a <= 1)) or np.any(a[:, 2] + 1e-9 < a[:, 0]):
                raise ValueError("Invalid score or purity < ACC")
        if not np.all(rows.final <= rows.initial) or not np.allclose(
                rows.reconstruction + rows.supervision, rows.final, rtol=1e-7):
            raise ValueError("Bad objective trace")
    return d.sort_values(KEY + ["repeat"])


def summarize(src, dest):
    dest.mkdir(exist_ok=True, parents=True)
    d = load(src)
    if not src.is_file():
        d.to_csv(dest / "trials.csv", index=False, float_format="%.12g")
    fits = d.groupby(KEY, as_index=False).mean(numeric_only=True)
    fits["decrease"] = 1 - fits.final / fits.initial
    group = fits.groupby(KEY[:-1])
    means = group[METRICS + FREE + START + ["decrease"]].mean()
    means = means.join(group[METRICS].std().add_suffix("_sd"))
    means = means.join(group[["fit_s", "eval_s"]].median()).join(group.size().rename("fits"))
    means.to_csv(dest / "summary.csv", float_format="%.8f")
    paper = pd.read_csv(HERE / "paper.csv")
    main = means.reset_index().query("part == 'main'")
    main = paper.rename(columns={m: "paper_" + m for m in METRICS}).merge(
        main, on=["dataset", "variant"], validate="one_to_one")
    for m in METRICS:
        main["delta_" + m] = main[m] - main["paper_" + m]
    main.to_csv(dest / "comparison.csv", index=False, float_format="%.8f")
    print(main[["name", "variant"] + METRICS + ["delta_" + m for m in METRICS]].round(4).to_string(index=False))
    for prefix in ("paper_", "competitor_", "start_"):
        win = [int((main[m] >= main[prefix + m]).sum()) for m in METRICS]
        print(prefix, "at or above per metric", win, "total", sum(win))
    print(len(d), "restarts across", len(fits), "fits")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    summarize(args.source, args.out)
