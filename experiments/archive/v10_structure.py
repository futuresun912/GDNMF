"""Validate the paired CMUPIE Figure 3 experiments and summarize by class count."""
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from v6_summary import SCORES, read

SEEDS = range(201, 207)
CLASSES = (20, 30, 40, 50, 60, 68)
BRANCHES = ("shallow", "deep", "full")
DEPTHS = ("depth1", "depth3", "depth4", "depth5")
MODELS = {k: BRANCHES + (DEPTHS if k == 68 else ()) for k in CLASSES}


def _check(rows, seed, k, model, full):
    key = (seed, k, model)
    if sorted(int(r["repeat"]) for r in rows) != list(range(1, 11)):
        raise ValueError(f"Missing or repeated starts in {key}")
    n = 42 * k
    depth = 2 if model in BRANCHES else int(model[-1])
    decay = .7 if n < 1024 else .3
    rank = min(1024, n)
    for _ in range(depth):
        rank = math.ceil(rank * decay)
    r = rows[0]
    expected = dict(seed=seed, n=n, q=math.ceil(n * .1), depth=depth, rank=rank,
                    decay=decay, alpha=10)
    if (r["dataset"] != "P27" or any(float(r[f]) != v for f, v in expected.items())
            or any(r[f] != full[f] for f in ("class_ids", "mask"))
            or not 0 <= float(r["loss"]) <= float(r["initial"]) < math.inf):
        raise ValueError(f"Invalid paired subset, fit or configuration in {key}")
    fixed = [f for f in r if f not in SCORES + ("repeat",)]
    for row in rows:
        if any(row[f] != r[f] for f in fixed):
            raise ValueError(f"Metadata varies within {key}")
        for prefix in ("", "free_"):
            a, b, c = (float(row[prefix + x]) for x in ("acc", "nmi", "purity"))
            if not (0 <= a <= c + 1e-10 and 0 <= b <= 1 and 0 <= c <= 1):
                raise ValueError(f"Invalid score in {key}")
    return dict(depth=depth, rank=rank, **{s: mean(float(x[s]) for x in rows) for s in SCORES})


def structure_rows(folder, fits, seeds=SEEDS, include_ten=False):
    """Average ten starts per seed, then equally weighted paired seeds.

    Full at K=68 also serves as depth two. Positive NMI differences and wins
    favor full over the row model. Depth changes width as well as layer count.
    """
    counts = (10,) + CLASSES if include_ten else CLASSES
    models = dict(MODELS)
    if include_ten:
        models[10] = BRANCHES
    seeds = tuple(seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected distinct structure seeds")
    results = defaultdict(list)
    for seed in seeds:
        groups = defaultdict(list)
        for r in read(Path(folder) / f"P27_{seed}.csv"):
            groups[int(r["classes"]), r["model"]].append(r)
        if groups.keys() != {(k, m) for k in counts for m in models[k]}:
            raise ValueError(f"Incomplete or unexpected structure groups in {seed}")
        previous = set()
        for k in counts:
            full = groups[k, "full"][0]
            ids = [int(x) for x in full["class_ids"].split("-")]
            mask = [int(x) for x in full["mask"].split("-")]
            if (len(ids) != k or ids != sorted(set(ids)) or not previous < set(ids)
                    or not 1 <= ids[0] <= ids[-1] <= 68
                    or not len(mask) == len(set(mask)) == math.ceil(42 * k * .1)
                    or min(mask) < 1 or max(mask) > 42 * k):
                raise ValueError(f"Invalid nested subset or label mask in {seed} K={k}")
            previous = set(ids)
            for model in models[k]:
                results[k, model].append(_check(groups[k, model], seed, k, model, full))
        ref = fits["P27", "joint", seed, "semi"]
        replay = results[68, "full"][-1]
        reference = groups[68, "full"][0]
        if (any(float(reference[f]) != float(ref[f]) for f in ("initial", "loss"))
                or any(not math.isclose(replay[s], float(ref[s]), rel_tol=0, abs_tol=1e-12)
                       for s in SCORES)):
            raise ValueError(f"Full model does not reproduce the paired fit in {seed}")

    rows = []
    for (k, model), runs in results.items():
        delta = [a["nmi"] - b["nmi"] for a, b in zip(results[k, "full"], runs)]
        rows.append(dict(dataset="P27", classes=k, model=model, depth=runs[0]["depth"],
                         rank=runs[0]["rank"], acc=mean(r["acc"] for r in runs),
                         nmi=mean(r["nmi"] for r in runs), purity=mean(r["purity"] for r in runs),
                         full_nmi_delta=mean(delta), full_nmi_wins=sum(x > 0 for x in delta)))
    return rows
