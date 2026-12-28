"""Validate paired comparisons and summarize all ten k-means starts per fit."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from v6_summary import METRICS, SCORES, SHAPES, read, write

FIRST, SECOND, FINAL = (81, 82, 83), (101, 102, 103), tuple(range(111, 117))
RELEASE = tuple(range(121, 127))
FROZEN = {"seed", "layer1", "pre", "decoded"}
CONTROL = "semi fixed_left fixed_right fixed_both collapsed feature basis shallow deep"
BLOCKS = {
    "release": (RELEASE, "seed layer1 pre unsup semi shuffled"),
    "reference": (RELEASE[:3], "unsup semi"),
    "cold": (FIRST, CONTROL),
    "matched": (RELEASE[:3], CONTROL),
    "repair": (FINAL[:3], "unsup semi"),
    "fix25": (FIRST, "unsup semi"),
    "main": (FIRST, "seed layer1 pre unsup semi shuffled decoded"),
    "confirm": (SECOND, "unsup semi"),
    "structure": (FIRST, CONTROL),
    "late": (FIRST, "pre unsup semi"),
    "random": (FIRST, "pre unsup semi"),
    "plain40": (FIRST, "unsup semi"),
    "inertial40": (FIRST, "unsup semi"),
    "final": (FINAL, "seed layer1 pre unsup semi shuffled"),
    "ablate": (FINAL[:3], CONTROL),
    "v6": (FINAL[:3], "unsup semi"),
}
ARCH = ("Y", "O", "P27")


def validate(key, rows):
    d, block, seed, model = key
    p, n, k = SHAPES[d]
    if sorted(int(r["repeat"]) for r in rows) != list(range(1, 11)):
        raise ValueError(f"Missing or repeated clustering start in {key}")
    fields = {c: v for c, v in rows[0].items() if c not in SCORES + ("repeat",)}
    for r in rows:
        if any(r[c] != v for c, v in fields.items()):
            raise ValueError(f"Metadata changes across starts in {key}")
        for prefix in ("", "free_"):
            a, b, c = (float(r[prefix + j]) for j in METRICS)
            if not (0 <= a <= c+1e-10 and 0 <= b <= 1 and 0 <= c <= 1):
                raise ValueError(f"Invalid scores in {key}")
    decay = .5 if d == "AR" and block not in ("v6", "reference") else .3
    rank = math.ceil(min(n, p)*decay)
    if model not in ("layer1", "decoded", "basis"):
        rank = math.ceil(rank*decay)
    supervised = model not in FROZEN and model != "unsup"
    expected = dict(n=n, classes=k, decay=decay, rank=rank, alpha=10 if supervised else 0,
                    q=math.ceil(.1*n) if supervised else 0)
    if any(float(fields[c]) != v for c, v in expected.items()):
        raise ValueError(f"Incorrect data, width or label count in {key}")
    cap = 120 if block in ("plain40", "inertial40", "cold") else 32
    if not 0 < int(fields["pre_steps"]) <= cap:
        raise ValueError(f"Invalid pretraining budget in {key}")
    if model not in FROZEN:
        initial, loss, rec, sup = (float(fields[x]) for x in
                                   ("initial", "loss", "reconstruction", "supervision"))
        if not (0 <= loss <= initial < math.inf and min(rec, sup) >= 0 and
                math.isclose(loss, rec+sup, rel_tol=1e-9) and (supervised or sup == 0)):
            raise ValueError(f"Invalid objective in {key}")
        if not (0 <= int(fields["steps"]) <= 4 and 0 <= float(fields["drift"]) < math.inf):
            raise ValueError(f"Invalid optimization trace in {key}")
    if supervised and not 0 <= float(fields["head_acc"]) <= 1:
        raise ValueError(f"Bad head accuracy in {key}")
    for c in ("setup_s", "pre_s", "fit_s", "fit_cpu", "eval_s"):
        if not 0 <= float(fields[c]) < math.inf:
            raise ValueError(f"Bad timing in {key}")
    return dict(fields, **{k: mean(float(r[k]) for r in rows) for k in SCORES})


def load(folder):
    fits = {}
    for d in SHAPES:
        for block, (seeds, models) in BLOCKS.items():
            if block in ("structure", "ablate") and d not in ARCH:
                continue
            if block in ("repair", "fix25") and d not in ("O", "P27"):
                continue
            for seed in seeds:
                path = folder / f"{d}_{block}_{seed:03}.csv"
                records = defaultdict(list)
                for row in read(path):
                    if (row["dataset"], row["block"], int(row["seed"])) != (d, block, seed):
                        raise ValueError(f"Wrong data or split in {path}")
                    records[row["model"]].append(row)
                if set(records) != set(models.split()):
                    raise ValueError(f"Missing or unexpected models in {path}")
                for model in models.split():
                    key = (d, block, seed, model)
                    fits[key] = validate(key, records[model])
    return fits


def table2(fits):
    refs = read(Path(__file__).with_name("paper.csv"))
    rows = []
    profiles = {b: [(b, seeds)] for b, (seeds, _) in BLOCKS.items()
                if b not in ("structure", "ablate", "matched", "cold")}
    profiles["development"] = [("main", FIRST), ("confirm", SECOND)]
    profiles["paired"] = [("final", FINAL[:3])]
    profiles["additional"] = [("final", FINAL[3:])]
    profiles["release_paired"] = [("release", RELEASE[:3])]
    profiles["release_extra"] = [("release", RELEASE[3:])]
    for profile, parts in profiles.items():
        for ref in refs:
            d, model = ref["dataset"], ref["variant"]
            if profile in ("repair", "fix25") and d not in ("O", "P27"):
                continue
            group = [fits[d, block, i, model] for block, numbers in parts for i in numbers]
            for c in METRICS:
                xs = [r[c] for r in group]
                obs, target = mean(xs), float(ref[c])
                rows.append(dict(profile=profile, dataset=d, model=model, metric=c,
                                 mean=obs, sd=stdev(xs), target=target, gap=obs-target,
                                 meets=int(obs >= target), count=sum(x >= target for x in xs),
                                 seeds=len(xs), free_mean=mean(r["free_"+c] for r in group)))
    return rows


def contrasts(fits):
    rows = []
    for (d, block, seed, model), a in fits.items():
        controls = []
        if block in ("structure", "ablate", "matched", "cold") and model == "semi":
            controls += [(block, b) for b in CONTROL.split()[1:]]
        if block in ("main", "final", "release") and model in ("unsup", "semi"):
            controls += [(block, b) for b in ("seed", "layer1", "pre")]
            if block == "main":
                controls.extend([("late", model), ("random", model)])
                if model == "unsup":
                    controls.append((block, "decoded"))
            if block == "release" and seed in RELEASE[:3]:
                controls.append(("reference", model))
            if block == "final" and seed in FINAL[:3]:
                controls.append(("v6", model))
            if model == "semi":
                controls.extend([(block, "unsup"), (block, "shuffled")])
        if block in ("repair", "fix25"):
            controls.append(("final" if block == "repair" else "main", model))
        if block == "inertial40":
            controls.append(("plain40", model))
        for other, name in controls:
            b = fits[d, other, seed, name]
            match = name.startswith("fixed_") or name == "collapsed"
            if match and (a["initial"] != b["initial"] or a["rank"] != b["rank"]):
                raise ValueError(f"Unmatched starting states for {d} {seed} {name}")
            delta = {c: a[c]-b[c] for c in SCORES}
            head = ""
            if int(a["q"]) and int(b["q"]):
                head = float(a["head_acc"])-float(b["head_acc"])
            drop = ""
            if a["alpha"] == b["alpha"] and name != "shuffled" and float(b["loss"]) > 0:
                drop = 1-float(a["loss"])/float(b["loss"])
            rows.append(dict(dataset=d, block=block, seed=seed, model=model, reference=other,
                             control=name, **delta, head_acc=head, relative_loss_drop=drop))
    return rows


def replication(fits):
    checks = []
    for d in SHAPES:
        for src, repeat in (("main", "structure"), ("final", "ablate"),
                            ("release", "matched"), ("inertial40", "cold")):
            if repeat in ("structure", "ablate") and d not in ARCH:
                continue
            for seed in BLOCKS[repeat][0]:
                a, b = [fits[d, x, seed, "semi"] for x in (src, repeat)]
                checks.append(dict(dataset=d, seed=seed, first=src, repeat=repeat,
                                   max_score_error=max(abs(a[c]-b[c]) for c in SCORES),
                                   loss_error=abs(float(a["loss"])-float(b["loss"]))))
    return checks


def summarize(folder, out):
    fits = load(folder)
    scores, pairs, checks = table2(fits), contrasts(fits), replication(fits)
    out.mkdir(parents=True, exist_ok=True)
    write(out/"fits.csv", list(fits.values()))
    write(out/"table2.csv", scores)
    write(out/"pairs.csv", pairs)
    write(out/"replication.csv", checks)
    print(len(fits), "groups with 10 starts each")
    for p in sorted({r["profile"] for r in scores}):
        rows = [r for r in scores if r["profile"] == p]
        print(p, sum(r["meets"] for r in rows), "/", len(rows), "seed-level",
              sum(r["count"] for r in rows), "/", sum(r["seeds"] for r in rows))
    print("Max absolute repeat differences",
          *(max(r[k] for r in checks) for k in ("max_score_error", "loss_error")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v7_results"))
    args = parser.parse_args()
    summarize(args.folder, args.out)
