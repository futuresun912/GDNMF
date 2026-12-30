"""Check and aggregate V2 trials. One mean per seed before any comparison."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = {"O": (20, 1440), "AR": (120, 3120), "P27": (68, 2856),
        "Y": (15, 165), "C": (20, 2386)}
DESIGN = {
    "main": (DATA, 5, "unsup soft warm0 warm10"),
    "control": (DATA, 3, "objective_only diffusion_only tied"),
    "prototype": (DATA, 3, "prototype0 prototype10"),
    "ablation": (["O", "P27", "Y"], 3, "basis feature linear deep layer1"),
    "depth": (["O", "P27", "Y"], 2, "d1 d2 d3 d4 d5"),
    "ratio": (["P27"], 2, "soft tied"),
    "subset": (["P27"], 2, "soft linear deep"),
    "plain": (["O", "P27", "Y"], 3, "soft basis feature linear deep tied warm0"),
    "hierarchy": (["O"], 3, "unsup_layer1"),
}
METRICS = ["acc", "nmi", "purity"]
SCORES = METRICS + ["free_" + c for c in METRICS]
KEY = ["data", "part", "model", "classes", "n", "observed", "seed"]
LOSSES = ["loss0", "loss1", "reconstruction", "supervision"]
TIMES = ["graph_s", "warm_s", "fit_s", "eval_s"]
META = ["rank", "steps"] + TIMES + LOSSES


def expected():
    for part, (datasets, seeds, models) in DESIGN.items():
        for data in datasets:
            k, n = DATA[data]
            for c in range(10, 61, 10) if part == "subset" else [k]:
                size = c * 42 if part == "subset" else n
                for frac in range(1, 5) if part == "ratio" else [1]:
                    for model in models.split():
                        for seed in range(1, seeds+1):
                            yield data, part, model, c, size, (size*frac+9)//10, seed


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def load(source):
    paths = ([source] if source.is_file() else
             [source / f"{d}_{p}.csv" for p, (ids, _, _) in DESIGN.items() for d in ids])
    raw = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in paths],
                    ignore_index=True).sort_values(KEY + ["repeat"])
    groups = raw.groupby(KEY, sort=True)
    require(set(groups.groups) == set(expected()), "Unexpected or missing experiments")
    require(raw["repeat"].isin(range(1, 11)).all() and groups.size().eq(10).all()
            and not raw.duplicated(KEY + ["repeat"]).any(), "Invalid clustering restarts")
    require((groups[META].nunique(dropna=False) == 1).all().all(), "Inconsistent fit metadata")
    require(raw[SCORES].ge(-1e-10).all().all() and raw[SCORES].le(1+1e-10).all().all(),
            "Invalid or missing scores")
    for prefix in ("", "free_"):
        require((raw[prefix+"purity"] + 1e-10 >= raw[prefix+"acc"]).all(), "Purity below ACC")
    fits = groups[META].first().join(groups[SCORES].mean()).reset_index()
    trained = ~fits.model.str.startswith("warm")
    z = fits[trained]
    require(np.isfinite(z[LOSSES]).all().all() and (z.loss1 <= z.loss0).all()
            and np.allclose(z.loss1, z.reconstruction+z.supervision, rtol=1e-9),
            "Invalid objective values")
    require(fits.loc[~trained, LOSSES].isna().all().all(), "Untrained control has losses")
    require((fits[TIMES] >= 0).all().all() and np.isfinite(fits[TIMES]).all().all(),
            "Invalid timing")
    fits["loss_drop"] = 1 - fits.loss1/fits.loss0
    return raw, fits


def comparison(fits):
    paper = pd.read_csv(ROOT / "paper.csv")
    old = pd.read_csv(ROOT / "comparison.csv")
    result = []
    for ref in paper.itertuples():
        d = ref.dataset
        table = fits[fits.data == d]
        v1 = old[(old.dataset == d) & (old.variant == ref.variant)].iloc[0]
        semi = ref.variant == "semi"
        cur = table[(table.part == "main") & (table.model == ("soft" if semi else "unsup"))]
        warm = table[(table.part == "main") & (table.model == ("warm10" if semi else "warm0"))]
        proto = table[table.model == ("prototype10" if semi else "prototype0")]
        row = dict(dataset=d, name=ref.name, variant=ref.variant, seeds=len(cur),
                   rank=cur["rank"].iat[0], labels=int(cur.observed.iat[0]) if semi else 0)
        for key in SCORES:
            row[key], row[key+"_sd"] = cur[key].mean(), cur[key].std()
            row["warm_"+key] = warm[key].mean()
            row["prototype_"+key] = proto[key].mean()
        for key in METRICS:
            row["paper_"+key] = getattr(ref, key)
            row["competitor_"+key] = getattr(ref, "competitor_"+key)
            row["v1_"+key] = v1[key]
        row["loss_drop"] = cur.loss_drop.mean()
        result.append(row)
    return pd.DataFrame(result)


def contrasts(fits):
    """Match only shared seeds. Preserve ties and exclude no negative effects."""
    fields = ["data", "classes", "n", "observed", "seed"]
    rows = []

    def compare(part, model, base="soft", refpart="main"):
        a = fits[(fits.part == refpart) & (fits.model == base)]
        b = fits[(fits.part == part) & (fits.model == model)]
        j = b.merge(a, on=fields, suffixes=("_b", "_a"), validate="one_to_one")
        require(len(j) == len(b), f"Unmatched {part}/{model}")
        if model not in ("layer1", "unsup_layer1"):
            require(j.rank_a.eq(j.rank_b).all(), "Mismatched output dimension")
        for key, g in j.groupby(fields[:-1]):
            for metric in SCORES:
                x, y = g[metric+"_a"], g[metric+"_b"]
                delta = x - y
                rows.append(dict(zip(fields[:-1], key), part=part, model=base,
                                 control=model, metric=metric, seeds=len(g),
                                 mean=x.mean(), control_mean=y.mean(), delta=delta.mean(),
                                 delta_sd=delta.std(), wins=(delta>1e-9).sum(),
                                 ties=(delta.abs()<=1e-9).sum(), losses=(delta < -1e-9).sum()))
    compare("main", "unsup")
    compare("main", "warm0", "unsup")
    compare("main", "warm10")
    compare("prototype", "prototype0", "prototype10", "prototype")
    for part in ("control", "ablation"):
        for model in DESIGN[part][2].split():
            compare(part, model)
    for model in DESIGN["plain"][2].split()[1:]:
        compare("plain", model, "soft", "plain")
    compare("hierarchy", "unsup_layer1", "unsup")
    for model in ("d1", "d3", "d4", "d5"):
        compare("depth", model, "d2", "depth")
    compare("ratio", "tied", "soft", "ratio")
    for model in ("linear", "deep"):
        compare("subset", model, "soft", "subset")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="run_v2 output directory or v2_trials.csv")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    raw, fits = load(args.source)
    comp, pairs = comparison(fits), contrasts(fits)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source.is_dir():
        raw.to_csv(args.out/"v2_trials.csv", index=False, float_format="%.12g", na_rep="NaN")
    for name, frame in (("comparison", comp), ("pairs", pairs)):
        frame.to_csv(args.out/f"v2_{name}.csv", index=False, float_format="%.10f")
    print(f"{len(raw)} restarts in {len(fits)} seed/model groups")
    print(comp[["name", "variant"] + SCORES].round(5).to_string(index=False))
    for key in ("paper", "competitor", "v1", "warm"):
        diff = np.array([comp[m]-comp[key+"_"+m] for m in METRICS])
        print(key, "wins/ties/losses", (diff>1e-9).sum(), (abs(diff)<=1e-9).sum(),
              (diff < -1e-9).sum())


if __name__ == "__main__":
    main()
