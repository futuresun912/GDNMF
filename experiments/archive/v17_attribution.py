"""Pair each synchronized fit with a single-side control on the same seed."""

from math import fsum, isfinite, sqrt
from statistics import mean

from v8_summary import FACTOR, METRICS

TOL = 1e-12


def _summary(block, dataset, control, groups):
    # Remove dataset means before pooling to avoid between-dataset confounding.
    centered = []
    for group in groups:
        x, y = mean(r["loss"] for r in group), mean(r["acc"] for r in group)
        centered.extend((r["loss"]-x, r["acc"]-y) for r in group)
    denom = sqrt(fsum(x*x for x, y in centered) * fsum(y*y for x, y in centered))
    corr = fsum(x*y for x, y in centered)/denom if denom else ""
    rows = [r for group in groups for r in group]
    improved = [r for r in rows if r["loss"] > TOL]
    out = dict(block=block, dataset=dataset, control=control, trials=len(rows),
               loss_reduction=mean(r["loss"] for r in rows), loss_acc_corr=corr,
               loss_win_acc_worse=sum(r["acc"] < -TOL for r in improved))
    for k in ("loss", *METRICS):
        out[k+"_wins"] = sum(r[k] > TOL for r in rows)
        out[k+"_ties"] = sum(abs(r[k]) <= TOL for r in rows)
        if k != "loss":
            out[k] = mean(r[k] for r in rows)
            out["loss_and_"+k+"_wins"] = sum(r[k] > TOL for r in improved)
    return out


def attribution(fits, seeds, *, paths=None, blocks=None):
    """Positive differences favor the full model. Blank correlations are undefined.

    Fits contain means over clustering starts. Supply the paths returned by
    v15_summary.load for exact replay checks, or validate schedules separately.
    Each 'all' row weights the same set of seeds equally in each dataset.
    """
    seeds = tuple(seeds)
    if blocks is None:
        blocks = [b for b in ("sync16", "sync17") if any(k[1] == b for k in fits)]
    datasets = sorted({d for d, b, i, m in fits if b in blocks})
    if not blocks or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected synchronized fits and distinct seeds")
    result = []
    full, left_fixed, right_fixed, both_fixed = FACTOR.split()
    for b in blocks:
        groups = {c: {d: [] for d in datasets} for c in (left_fixed, right_fixed)}
        for d in datasets:
            for i in seeds:
                keys = [(d, b, i, m) for m in (full, left_fixed, right_fixed, both_fixed)]
                if any(k not in fits or (paths is not None and k not in paths) for k in keys):
                    raise ValueError(f"Incomplete synchronized quartet for {d} {b} {i}")
                a = fits[keys[0]]
                initial = float(a["initial"])
                if not (isfinite(initial) and initial > 0):
                    raise ValueError(f"Invalid initial objective for {d} {b} {i}")
                for k in keys[1:]:
                    r = fits[k]
                    if (any(r[t] != a[t] for t in ("initial", "steps", "step_sum")) or
                            (paths is not None and paths[k] != paths[keys[0]])):
                        raise ValueError(f"Unmatched starting loss or schedule for {k}")
                    if k[-1] != both_fixed:
                        loss = (float(r["loss"])-float(a["loss"]))/initial
                        groups[k[-1]][d].append(dict(loss=loss, **{t: a[t]-r[t] for t in METRICS}))
        for control, by_dataset in groups.items():
            result.extend(_summary(b, d, control, [g]) for d, g in by_dataset.items())
            result.append(_summary(b, "all", control, list(by_dataset.values())))
    return result
