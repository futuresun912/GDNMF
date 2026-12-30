"""Validate the graph-free study and compare paired seed means, never best starts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
DATA = {"O": (20, 1440), "AR": (120, 3120), "P27": (68, 2856),
        "Y": (15, 165), "C": (20, 2386)}
ABC = ("O", "P27", "Y")
DESIGN = {
    "main": (DATA, range(1, 6), "unsup soft start0 start10"),
    "control": (DATA, range(1, 4), "loss_only start_only tied joint_gd"),
    "core": (DATA, [4, 5], "loss_only"),
    "structure": (ABC, range(1, 4), "basis feature linear deep layer1 d1 d3"),
    "core_structure": (ABC, range(1, 4), "basis feature linear deep tied layer1"),
    "depth": (ABC, range(1, 4), "d4 d5"),
    "hierarchy": (["O"], range(1, 4), "unsup_layer1"),
    "subset": (["P27"], [1, 2], "soft linear deep"),
    "ratio": (["P27"], [1, 2], "soft tied"),
}
MAIN = ["acc", "nmi", "purity"]
SCORES = MAIN + ["free_" + m for m in MAIN]
GROUP = ["data", "part", "model", "seed", "classes", "n", "excluded"]
TIMES = ["dict_s", "guide_s", "fit_s", "score_s"]
LOSSES = ["loss0", "loss1", "recon0", "recon1", "super0", "super1"]
META = ["rank", "labels", "steps"] + TIMES + LOSSES


def check(ok, message):
    if not ok:
        raise ValueError(message)


def expected():
    for part, (ids, seeds, models) in DESIGN.items():
        for data in ids:
            k, n = DATA[data]
            for count in (range(10, 61, 10) if part == "subset" else [k]):
                size = count * 42 if part == "subset" else n
                for rate in (range(2, 5) if part == "ratio" else [1]):
                    for model in models.split():
                        for seed in seeds:
                            yield data, part, model, seed, count, size, (size*rate+9)//10


def load(source):
    paths = ([source] if source.is_file() else
             [source / f"{d}_{p}.csv" for p, (ids, _, _) in DESIGN.items() for d in ids])
    raw = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in paths],
                    ignore_index=True).sort_values(GROUP + ["repeat"])
    g = raw.groupby(GROUP)
    check(set(g.groups) == set(expected()) and not raw[GROUP].isna().any().any(),
          "Missing or unexpected experiment")
    check(raw["repeat"].isin(range(1, 11)).all() and not raw.duplicated(GROUP+["repeat"]).any()
          and g.size().eq(10).all(), "Expected ten unique restarts")
    check(g[META].nunique(dropna=False).eq(1).all().all(), "Metadata vary within a fit")
    check(raw[SCORES].ge(0).all().all() and raw[SCORES].le(1+1e-10).all().all(),
          "Invalid scores")
    for prefix in ("", "free_"):
        check((raw[prefix+"purity"]+1e-10 >= raw[prefix+"acc"]).all(), "Purity below ACC")
    fits = g[META].first().join(g[SCORES].mean()).reset_index()
    free = fits.model.isin(["start0", "unsup", "unsup_layer1"])
    check(np.array_equal(fits.labels, np.where(free, 0, fits.excluded)), "Label count mismatch")
    check(np.isfinite(fits[TIMES]).all().all() and fits[TIMES].ge(0).all().all(), "Invalid time")
    trained = ~fits.model.isin(["start0", "start10"])
    z = fits[trained]
    check(np.isfinite(z[LOSSES]).all().all() and (z.loss1 <= z.loss0).all()
          and np.allclose(z.loss1, z.recon1+z.super1, rtol=1e-9)
          and np.allclose(z.loss0, z.recon0+z.super0, rtol=1e-9), "Inconsistent losses")
    check(fits.loc[~trained, LOSSES].isna().all().all(), "Unexpected loss on start")
    fits["drop"] = 1-fits.loss1/fits.loss0
    return raw, fits


def main_table(fits):
    paper = pd.read_csv(DIR / "paper.csv")
    rows = []
    for ref in paper.itertuples():
        models = ["unsup"] if ref.variant == "unsup" else ["loss_only", "soft"]
        for model in models:
            z = fits[(fits.data == ref.dataset) & (fits.model == model)
                     & fits.part.isin(["main", "control", "core"])]
            check(len(z) == 5, "Expected five seeds")
            row = dict(data=ref.dataset, name=ref.name, model=model, seeds=len(z),
                       rank=z["rank"].iat[0], labels=z.labels.iat[0], loss_drop=z["drop"].mean())
            for m in SCORES:
                row[m] = z[m].mean()
                row[m+"_sd"] = z[m].std()
            for m in MAIN:
                row["paper_"+m] = getattr(ref, m)
                row["competitor_"+m] = getattr(ref, "competitor_"+m)
                row["delta_"+m] = row[m]-getattr(ref, m)
            rows.append(row)
    return pd.DataFrame(rows)


def pairs(fits):
    rows = []
    keys = ["data", "classes", "n", "excluded", "seed"]

    def compare(part, model, base="soft", ref="main", limit=5):
        a = fits[(fits.part == ref) & (fits.model == base)]
        b = fits[(fits.part == part) & (fits.model == model) & (fits.seed <= limit)]
        z = b.merge(a, on=keys, suffixes=("_b", "_a"), validate="one_to_one")
        check(len(z) == len(b) and len(z) > 0, f"Unmatched {part} {model}")
        check(z.rank_a.eq(z.rank_b).all(), "Rank mismatch")
        if model in ("layer1", "unsup_layer1"):
            check(np.allclose(z.loss1_a, z.loss1_b, rtol=1e-6), "Different layer fits")
        for key, g in z.groupby(keys[:-1]):
            for metric in SCORES+["loss1", "recon1", "super1"]:
                x, y = g[metric+"_a"], g[metric+"_b"]
                if x.isna().any() or y.isna().any():
                    continue
                # Different objectives have no common total or label loss.
                if metric in ("loss1", "super1") and (model in ("unsup", "start_only")
                                                       or base == "unsup"):
                    continue
                delta = x-y
                gain = delta if metric in SCORES else -delta
                rows.append(dict(zip(keys[:-1], key), part=part, model=base, control=model,
                                 metric=metric, seeds=len(g), mean=x.mean(), control_mean=y.mean(),
                                 delta=delta.mean(), delta_sd=delta.std(), wins=(gain>1e-9).sum(),
                                 ties=(gain.abs()<=1e-9).sum(), losses=(gain < -1e-9).sum()))

    fits = fits.copy()
    fits.loc[fits.part == "core", "part"] = "control"
    for model, start, ref in [("soft", "start10", "main"), ("unsup", "start0", "main"),
                              ("loss_only", "start0", "control")]:
        compare("main", start, model, ref)
    compare("main", "unsup")
    compare("main", "unsup", "loss_only", "control")
    for part in ("control", "structure", "depth"):
        for variant in DESIGN[part][2].split():
            compare(part, variant)
    for variant in DESIGN["core_structure"][2].split():
        compare("core_structure", variant, "loss_only", "control")
    compare("hierarchy", "unsup_layer1", "unsup")
    compare("ratio", "tied", "soft", "ratio")
    for variant in ("linear", "deep"):
        compare("subset", variant, "soft", "subset")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="run_v3 directory or archived v3_trials.csv")
    parser.add_argument("--out", type=Path, default=Path("v3_results"))
    args = parser.parse_args()
    raw, fits = load(args.source)
    result = main_table(fits)
    contrasts = pairs(fits)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.source.is_dir():
        raw.to_csv(args.out/"v3_trials.csv", index=False, float_format="%.12g", na_rep="NaN")
    for name, table in (("comparison", result), ("pairs", contrasts)):
        table.to_csv(args.out/f"v3_{name}.csv", index=False, float_format="%.10f")
    print(f"{len(raw)} restarts, {len(fits)} evaluation groups, {len(contrasts)} contrasts")
    print(result[["name", "model"] + SCORES].round(5).to_string(index=False))
    for mode in ("loss_only", "soft"):
        rows = result[result.model.isin(["unsup", mode])]
        for ref in ("paper_", "competitor_"):
            margins = np.array([rows[m]-rows[ref+m] for m in MAIN])
            print(mode, ref, "wins/ties/losses", (margins>1e-9).sum(),
                  (abs(margins)<=1e-9).sum(), (margins < -1e-9).sum())


if __name__ == "__main__":
    main()
