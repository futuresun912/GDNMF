"""Validate and aggregate the complete paired_v4 study, retaining all starts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IDS = ["O", "AR", "P27", "Y", "C"]
STRUCT = ["O", "P27", "Y"]
SCORES = ["acc", "nmi", "purity"]
EXTRA = ["free_" + x for x in SCORES] + ["predict", "mse", "abstain"]
KEYS = ["data", "part", "model", "classes", "budget", "seed"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected():
    classes = dict(zip(IDS, [20, 120, 68, 15, 20]))
    for data in IDS:
        k = classes[data]
        for seed in range(1, 6):
            for model in ("start0", "unsup", "loss_only", "start10", "guided",
                          "unsup_layer1", "loss_only_layer1", "guided_layer1"):
                yield data, "main", model, k, 10, seed
            if seed > 3:
                continue
            yield data, "v3", "v3", k, 10, seed
            if data in STRUCT:
                for model in ("basis", "feature", "linear", "deep", "tied", "d1", "d3", "d4", "d5"):
                    yield data, "structure", model, k, 10, seed
            if data != "P27":
                continue
            for b in [20, 30, 40]:
                for model in ["loss_only", "tied"]:
                    yield data, "ratio", model, k, b, seed
            if seed <= 2:
                for count in range(10, 61, 10):
                    for model in ["loss_only", "linear", "deep"]:
                        yield data, "subset", model, count, 10, seed


def aggregate(raw):
    counts = raw.groupby(KEYS).size()
    require(set(counts.index) == set(expected()), "Missing or unexpected study groups")
    require((counts == 10).all() and len(raw) == 10 * len(counts)
            and raw["repeat"].isin(range(1, 11)).all()
            and not raw.duplicated(KEYS + ["repeat"]).any(), "Expected 10 distinct restarts")
    scores = raw[SCORES + EXTRA[:3]].to_numpy()
    require(np.all((scores >= 0) & (scores <= 1)), "Invalid clustering scores")
    require((raw.purity >= raw.acc).all() and (raw.free_purity >= raw.free_acc).all(),
            "Purity must be at least Hungarian accuracy")
    supervised = ~raw.model.isin(["start0", "unsup", "unsup_layer1"])
    q = np.ceil(raw.n * raw.budget / 100)
    require((raw.labels == np.where(supervised, q, 0)).all(), "Invalid label count")
    fitted = ~raw.model.isin(["start0", "start10"])
    losses = ["loss0", "loss1", "recon0", "recon1", "super0", "super1"]
    z = raw[fitted]
    require(np.isfinite(z[losses]).all().all() and (z.loss1 <= z.loss0).all(),
            "Nonfinite or increasing loss")
    for t in ("0", "1"):
        require(np.allclose(z["loss"+t], z["recon"+t] + z["super"+t]), "Loss mismatch")
    z = raw.loc[supervised & fitted]
    require(z.predict.between(0, 1).all() and np.isfinite(z.mse).all()
            and z.abstain.between(0, 1).all(), "Invalid transductive scores")
    # The first averaging unit is the split. Restarts are never treated as
    # independent draws of observed labels.
    return raw.drop(columns="repeat").groupby(KEYS, as_index=False).mean(numeric_only=True)


def comparison(fits):
    paper = pd.read_csv(Path(__file__).with_name("paper.csv"))
    rows = []
    for key in paper.itertuples():
        models = ("start0", "unsup") if key.variant == "unsup" else (
            "start0", "loss_only", "start10", "guided", "v3")
        for model in models:
            x = fits[(fits.data == key.dataset) & (fits.model == model)
                     & fits.part.isin(["main", "v3"])]
            for metric in SCORES:
                target = getattr(key, metric)
                competitor = getattr(key, "competitor_" + metric)
                value = x[metric].mean()
                rows.append(dict(data=key.dataset, name=key.name, task=key.variant, model=model,
                                 metric=metric, splits=len(x), mean=value, sd=x[metric].std(),
                                 target=target, delta=value-target, meets=value >= target,
                                 competitor=competitor, vs_best=value-competitor,
                                 at_least_best=value >= competitor))
    return pd.DataFrame(rows)


def pairs(fits):
    keys = ["data", "classes", "budget", "seed"]
    grid = fits.set_index(keys + ["model"])
    require(grid.index.is_unique, "Ambiguous paired key")
    for ref, controls in [
        ("guided", ["v3", "start10", "unsup", "loss_only", "guided_layer1"]),
        ("unsup", ["start0", "unsup_layer1"]),
        ("loss_only", ["unsup", "start0", "loss_only_layer1", "basis", "feature",
                       "linear", "deep", "tied", "d1", "d3", "d4", "d5"])
    ]:
        for other in controls:
            a, b = (grid.xs(model, level="model") for model in (ref, other))
            shared = a.index.intersection(b.index)
            fields = SCORES + EXTRA + ["loss1", "recon1", "super1"]
            delta = a.loc[shared, fields] - b.loc[shared, fields]
            delta["model"] = ref
            delta["control"] = other
            yield delta.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v4_results"))
    args = parser.parse_args()
    files = sorted(args.runs.glob("*_*.csv"))
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    fits = aggregate(raw)
    comp = comparison(fits)
    deltas = pd.concat(pairs(fits), ignore_index=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in [("trials", raw), ("fits", fits), ("comparison", comp), ("pairs", deltas)]:
        table.to_csv(args.out / ("v4_" + name + ".csv"), index=False)
    print(comp.groupby(["task", "model"])[["meets", "at_least_best"]].sum())
    print("Pairs are model minus control. Lower MSE and losses are better.")


if __name__ == "__main__":
    main()
