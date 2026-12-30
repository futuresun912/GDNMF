"""Check all V6 observations and summarize paired effects without selecting runs."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev, median

SHAPES = {"Y": (1024, 165, 15), "O": (1024, 1440, 20), "AR": (560, 3120, 120),
          "C": (928, 2386, 20), "P27": (1024, 2856, 68)}
FIRST, NEW = (11, 12, 13), (21, 22, 23)
SEEDS = {"warm": FIRST, "speed": FIRST, "random": (11,), "confirm": NEW,
         "width": FIRST + NEW, "ablate": NEW}
MODELS = {"ablate": "fast fast_free basis feature deep shallow layer1",
          "warm": "seed pre old matched full strong shuffled old_free free",
          "speed": "matched full fast fast_free",
          "confirm": "old matched fast fast_free fast_shuffled",
          "random": "pre matched full old_free free",
          "width": "seed pre matched full free shuffled fast fast_free"}
METRICS = ("acc", "nmi", "purity")
SCORES = METRICS + tuple("free_" + c for c in METRICS)
FROZEN = {"seed", "pre", "layer1"}
NO_LABELS = FROZEN | {"free", "fast_free", "old_free"}


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(key, rows):
    d, study, seed, model = key
    p, n, k = SHAPES[d]
    if sorted(int(r["repeat"]) for r in rows) != list(range(1, 11)):
        raise ValueError(f"Missing or repeated starts for {key}")
    fields = {c: v for c, v in rows[0].items() if c not in SCORES + ("repeat",)}
    rate = .5 if study == "width" else .3
    rank = math.ceil(min(p, n)*rate)
    if model not in ("basis", "layer1"):
        rank = math.ceil(rank*rate)
    alpha = 0 if model in NO_LABELS else 100 if model in ("old", "strong") else 10
    expected = dict(n=n, classes=k, q=math.ceil(n*.1) if alpha else 0, alpha=alpha, rank=rank)
    if any(float(fields[c]) != v for c, v in expected.items()):
        raise ValueError(f"Wrong rank, data or labels for {key}")
    for r in rows:
        if any(r[c] != v for c, v in fields.items()):
            raise ValueError(f"Metadata varies within {key}")
        for prefix in ("", "free_"):
            a, b, c = (float(r[prefix + m]) for m in METRICS)
            if not (0 <= a <= c+1e-10 and c <= 1+1e-10 and 0 <= b <= 1+1e-10):
                raise ValueError(f"Invalid score in {key}")
    if model not in FROZEN:
        f, a, b, drift = (float(fields[c]) for c in ("loss", "rec", "super", "drift"))
        if not (math.isfinite(f) and math.isfinite(drift) and min(a, b, drift) >= 0
                and math.isclose(f, a+b, rel_tol=1e-9) and (alpha or b == 0)):
            raise ValueError(f"Bad double-precision loss or code change in {key}")
        if not 0 <= int(fields["steps"]) <= (4 if model.startswith("fast") or study == "ablate" else 8):
            raise ValueError(f"Wrong step count in {key}")
        if any(not 0 < float(fields[c]) < math.inf for c in ("fit_s", "fit_cpu")):
            raise ValueError(f"Invalid timer for {key}")
    if alpha and not (0 <= float(fields["head_acc"]) <= 1 and
                      0 <= float(fields["head_mse"]) < math.inf):
        raise ValueError(f"Invalid prediction in {key}")
    return dict(fields, **{c: mean(float(r[c]) for r in rows) for c in SCORES})


def load(folder):
    fits = {}
    for d in SHAPES:
        for study, seeds in SEEDS.items():
            if study == "width" and d != "AR":
                continue
            if study == "ablate" and d not in ("Y", "O", "P27"):
                continue
            names = MODELS[study].split()
            if study == "warm" and d in ("Y", "O", "P27"):
                names += "basis feature deep shallow layer1".split()
            for seed in seeds:
                path = folder / f"{d}_{study}_{seed:02}.csv"
                groups = defaultdict(list)
                for r in read(path):
                    if (r["dataset"], r["study"], int(r["seed"])) != (d, study, seed):
                        raise ValueError(f"Unexpected key in {path}")
                    groups[r["model"]].append(r)
                if set(groups) != set(names):
                    raise ValueError(f"Missing or unexpected models in {path}")
                for name in names:
                    key = (d, study, seed, name)
                    fits[key] = validate(key, groups[name])
    return fits


def table2(fits):
    # Keep each solver fixed across an entire suite. Width is AR-only.
    profiles = [
        ("warm", "v5", "old_free", "old"), ("warm", "v5_equal", "old_free", "matched"),
        ("warm", "v6", "free", "full"), ("warm", "v6_high", "free", "strong"),
        ("speed", "fast", "fast_free", "fast"), ("confirm", "fast", "fast_free", "fast"),
        ("pooled", "fast", "fast_free", "fast"),
        ("random", "v5_equal", "old_free", "matched"), ("random", "v6", "free", "full"),
        ("width", "v6", "free", "full"), ("width", "fast", "fast_free", "fast")]
    rows = []
    for study, profile, unsup, semi in profiles:
        for ref in read(Path(__file__).with_name("paper.csv")):
            d = ref["dataset"]
            if study == "width" and d != "AR":
                continue
            model = unsup if ref["variant"] == "unsup" else semi
            if study == "pooled":
                records = [fits[d, block, seed, model] for block in ("speed", "confirm")
                           for seed in SEEDS[block]]
            else:
                records = [fits[d, study, seed, model] for seed in SEEDS[study]]
            for c in METRICS:
                xs = [r[c] for r in records]
                value, target = mean(xs), float(ref[c])
                rows.append(dict(dataset=d, study=study, profile=profile, variant=ref["variant"],
                                 metric=c, mean=value, sd=stdev(xs) if len(xs)>1 else "",
                                 target=target, gap=value-target, meets=int(value>=target),
                                 count=sum(x>=target for x in xs), seeds=len(xs),
                                 free_mean=mean(r["free_"+c] for r in records)))
    return rows


def compare(fits):
    rows = []
    contrasts = [("full", "matched"), ("full", "free"), ("full", "shuffled"),
                 ("strong", "old"), ("free", "old_free"), ("free", "layer1"),
                 ("fast", "matched"), ("fast", "full"), ("fast", "fast_free"),
                 ("fast", "fast_shuffled"), ("fast", "old"), ("fast_free", "layer1")]
    contrasts += [(x, y) for x in ("full", "free") for y in ("seed", "pre")]
    contrasts += [(x, y) for x in ("full", "fast") for y in ("feature", "basis", "shallow", "deep")]
    for (d, study, seed, name), a in fits.items():
        for candidate, control in contrasts:
            key = (d, study, seed, control)
            if name != candidate or key not in fits:
                continue
            b = fits[key]
            delta = {c: a[c]-b[c] for c in SCORES}
            if a["q"] == "0" or b["q"] == "0":
                head = ""
            else:
                head = float(a["head_acc"])-float(b["head_acc"])
            # Loss is comparable only at the same alpha and with the same targets.
            loss_drop = ""
            if (control not in FROZEN and a["alpha"] == b["alpha"] and
                    "shuffled" not in control and float(b["loss"])>0):
                loss_drop = 1-float(a["loss"])/float(b["loss"])
            rows.append(dict(dataset=d, study=study, seed=seed, model=name, control=control,
                             **delta, head_acc=head, relative_loss_drop=loss_drop))
    return rows


def timing(fits):
    rows = []
    for d in SHAPES:
        for seed in FIRST:
            for ref in ("matched", "full"):
                a = fits[d, "speed", seed, "fast"]
                b = fits[d, "speed", seed, ref]
                rows.append(dict(dataset=d, seed=seed, reference=ref,
                                 wall_ratio=float(b["fit_s"])/float(a["fit_s"]),
                                 cpu_ratio=float(b["fit_cpu"])/float(a["fit_cpu"]),
                                 relative_loss=float(a["loss"])/float(b["loss"])))
    return rows


def replication(fits):
    # Overlap is diagnostic and does not increase the number of seeds.
    checks = []
    for d in SHAPES:
        for left, right, models in (("warm", "speed", ("matched", "full")),
                                    ("confirm", "ablate", ("fast", "fast_free"))):
            for seed in SEEDS[left]:
                for model in models:
                    key = (d, right, seed, model)
                    if key not in fits:
                        continue
                    a, b = fits[d, left, seed, model], fits[key]
                    delta = max(abs(a[c]-b[c]) for c in SCORES)
                    checks.append(dict(dataset=d, seed=seed, model=model, first=left,
                                       repeat=right, max_metric_difference=delta,
                                       loss_difference=abs(float(a["loss"])-float(b["loss"]))))
    return checks


def summarize(folder, out):
    fits = load(folder)
    out.mkdir(exist_ok=True, parents=True)
    scores, times = table2(fits), timing(fits)
    write(out/"fits.csv", list(fits.values()))
    write(out/"table2.csv", scores)
    write(out/"pairs.csv", compare(fits))
    write(out/"timing.csv", times)
    write(out/"replication.csv", replication(fits))
    print(f"{len(fits)} scoring groups with 10 restarts each")
    for study, profile in sorted({(r["study"], r["profile"]) for r in scores}):
        group = [r for r in scores if (r["study"], r["profile"]) == (study, profile)]
        print(study, profile, sum(r["meets"] for r in group), "/", len(group),
              "seed-level", sum(r["count"] for r in group), "/", sum(r["seeds"] for r in group))
    for ref in ("matched", "full"):
        group = [r for r in times if r["reference"] == ref]
        print("Fast profile versus", ref, "median wall and CPU ratios",
              *(round(median(r[c] for r in group), 3) for c in ("wall_ratio", "cpu_ratio")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v6_results"))
    args = parser.parse_args()
    summarize(args.folder, args.out)
