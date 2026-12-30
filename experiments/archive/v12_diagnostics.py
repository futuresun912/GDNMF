"""Check fixed-decay depths and optional grouped transport on paired V12 starts."""
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, median

from v6_summary import SHAPES, SCORES, read

DEPTH_DATA = ("Y", "O", "P27")
DEPTHS = range(1, 6)
SIZES = (2048, 4096, 8192, 16384)


def _scores(rows, key):
    """Average ten complete clustering starts without selecting a winner."""
    if sorted(int(r["repeat"]) for r in rows) != list(range(1, 11)):
        raise ValueError(f"Missing or repeated starts in {key}")
    first = rows[0]
    if not 0 <= float(first["loss"]) <= float(first["initial"]) < math.inf:
        raise ValueError(f"Invalid objective in {key}")
    fixed = set(first).difference(SCORES, {"repeat"})
    for row in rows:
        if any(row[k] != first[k] for k in fixed):
            raise ValueError(f"Metadata varies within {key}")
        for prefix in ("", "free_"):
            a, b, c = (float(row[prefix + x]) for x in ("acc", "nmi", "purity"))
            if not (0 <= a <= c + 1e-10 and 0 <= b <= 1 and 0 <= c <= 1):
                raise ValueError(f"Invalid score in {key}")
    return {s: mean(float(r[s]) for r in rows) for s in SCORES}


def _replay(row, scores, fit, key):
    if (any(float(row[f]) != float(fit[f]) for f in ("initial", "loss"))
            or any(not math.isclose(scores[f], float(fit[f]), rel_tol=0, abs_tol=1e-12)
                   for f in SCORES)):
        raise ValueError(f"Joint replay mismatch for {key}")


def depth_rows(folder, fits, seeds):
    """Compare matched depth pairs at alpha=100, decay=.3. Only COIL20
    has the same two-layer configuration as its main semi-supervised run.
    """
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct depth seeds")
    out = []
    for d in DEPTH_DATA:
        p, n, classes = SHAPES[d]
        q = math.ceil(n / 10)
        stats = defaultdict(list)
        for i in seeds:
            groups = defaultdict(list)
            for r in read(Path(folder) / f"{d}_{i}.csv"):
                groups[int(r["depth"])].append(r)
            if groups.keys() != set(DEPTHS):
                raise ValueError(f"Unexpected depth groups for {d} {i}")
            mask = groups[2][0]["mask"]
            idx = [int(x) for x in mask.split("-")]
            if len(idx) != q or len(set(idx)) != q or min(idx) < 1 or max(idx) > n:
                raise ValueError(f"Invalid mask for {d} {i}")
            rank = min(p, n)
            for k in DEPTHS:
                rank = math.ceil(.3 * rank)
                r = groups[k][0]
                key = (d, i, k)
                expected = dict(seed=i, n=n, classes=classes, q=q, rank=rank, alpha=100, decay=.3)
                if (r["dataset"] != d or r["mask"] != mask
                        or any(float(r[f]) != value for f, value in expected.items())):
                    raise ValueError(f"Unmatched mask or configuration for {key}")
                scores = _scores(groups[k], key)
                if d == "O" and k == 2:
                    _replay(r, scores, fits[d, "joint", i, "semi"], key)
                stats[k].append(dict(rank=rank, **scores))
        for k, runs in stats.items():
            delta = [a["nmi"] - b["nmi"] for a, b in zip(stats[2], runs)]
            out.append(dict(dataset=d, depth=k, rank=runs[0]["rank"], seeds=len(seeds),
                            **{s: mean(r[s] for r in runs) for s in SCORES},
                            two_nmi_delta=mean(delta), two_nmi_wins=sum(x > 1e-12 for x in delta),
                            nmi_wins_vs_two=sum(x < -1e-12 for x in delta)))
    return out


def _kernel_rows(path):
    groups = defaultdict(list)
    for r in read(path):
        groups[int(r["samples"])].append(r)
    if groups.keys() != set(SIZES):
        raise ValueError("Invalid kernel sample counts")
    out = []
    for n in SIZES:
        q = math.ceil(n / 10)
        rows = groups[n]
        if sorted(int(r["repeat"]) for r in rows) != list(range(1, 6)):
            raise ValueError(f"Missing or repeated kernel timings at {n}")
        times, errors = [], []
        for r in rows:
            x, y, err = map(float, (r["exact_cpu"], r["grouped_cpu"], r["relative_error"]))
            if (int(r["observed"]) != q or int(r["classes"]) != 20 or int(r["groups"]) != 80
                    or not (0 < x < math.inf and 0 < y < math.inf and 0 <= err < math.inf)):
                raise ValueError(f"Invalid kernel measurement at {n}")
            times.append((x, y))
            errors.append(err)
        out.append(dict(samples=n, observed=q, classes=20, groups=80, repeats=len(rows),
                        exact_cpu=median(x for x, _ in times), grouped_cpu=median(y for _, y in times),
                        cpu_ratio=median(x / y for x, y in times), relative_error=median(errors)))
    return out


def scaling_rows(folder, fits, seeds):
    """Return random-kernel costs separately from bounded-minus-exact scores.

    The real-data diagnostic uses only the first two study seeds. The kernel
    ratio is a median of paired CPU ratios, not a training time measurement.
    """
    folder = Path(folder)
    seeds = tuple(seeds)[:2]
    if len(set(seeds)) != 2:
        raise ValueError("Expected two distinct bounded seeds")
    kernel = _kernel_rows(folder / "kernel.csv")
    groups = defaultdict(list)
    for r in read(folder / "bounded.csv"):
        groups[r["dataset"], int(r["seed"])].append(r)
    if groups.keys() != {(d, i) for d in SHAPES for i in seeds}:
        raise ValueError("Missing or unexpected bounded trials")
    out = []
    for d, (_, n, k) in SHAPES.items():
        q = math.ceil(n / 10)
        counts, exact, bounded = [], [], []
        for i in seeds:
            fit = fits[d, "joint", i, "semi"]
            rows = groups[d, i]
            r = rows[0]
            count = int(r["groups"])
            if (int(r["observed"]) != q or not min(q, 4) <= count <= min(q, 4*k)
                    or float(r["initial"]) != float(fit["initial"])):
                raise ValueError(f"Unmatched bounded fit for {d} {i}")
            scores = _scores(rows, (d, i))
            if count == q:
                _replay(r, scores, fit, (d, i))
            counts.append(count)
            exact.append(fit)
            bounded.append(scores)
        row = dict(dataset=d, seeds=len(seeds), observed=q, groups=mean(counts))
        for s in SCORES:
            row["exact_" + s] = mean(float(r[s]) for r in exact)
            row["bounded_" + s] = mean(r[s] for r in bounded)
            row["delta_" + s] = row["bounded_" + s] - row["exact_" + s]
        out.append(row)
    return kernel, out


def confirmation_rows(folder):
    """Three additional masks, recorded separately from the main six."""
    models = ("v11", "joint", "code")
    seeds = (261, 262, 263)
    out = []
    for d, (_, n, _) in SHAPES.items():
        groups = defaultdict(list)
        for r in read(Path(folder)/(d + ".csv")):
            if r["dataset"] != d or int(r["q"]) != math.ceil(n/10):
                raise ValueError(f"Invalid confirmation input for {d}")
            groups[int(r["seed"]), r["model"]].append(r)
        if groups.keys() != {(i, m) for i in seeds for m in models}:
            raise ValueError(f"Unexpected confirmation groups for {d}")
        for i in seeds:
            initial = groups[i, "v11"][0]["initial"]
            for m in models:
                rows = groups[i, m]
                if rows[0]["initial"] != initial:
                    raise ValueError(f"Unequal confirmation starts for {d} {i}")
                out.append(dict(dataset=d, seed=i, model=m, **_scores(rows, (d, i, m))))
    return out
