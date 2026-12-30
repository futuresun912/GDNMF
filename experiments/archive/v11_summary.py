"""Check the V11 paired study, including common accepted steps across freezes."""
import argparse
from collections import defaultdict
from pathlib import Path
from math import isclose, isfinite
from statistics import mean

import v8_summary as v8
import v10_summary as v10
from v8_summary import FACTOR, FROZEN, SCORES, SHAPES, read, write

NEW = tuple(range(221, 227))
MODELS = {
    "joint": "pre start unsup semi shuffled",
    "control": FACTOR + " unsup feature basis",
    "factor": FACTOR + " feature basis",
    "uniform": FACTOR,
    "sync": FACTOR,
    "short": "unsup semi",
}
BLOCKS = {b: (NEW, s) for b, s in MODELS.items()}
QUARTETS = ("control", "factor", "uniform", "sync")
PROFILES = {b: (b, NEW) for b in ("joint", "control", "short")}
PROFILES.update(joint_first=("joint", NEW[:3]), joint_extra=("joint", NEW[3:]))


def validate(key, rows):
    return v10.validate(key, rows, legacy_control=False)


def load(folder):
    return v10.load(folder, blocks=BLOCKS, validator=validate, peers=QUARTETS + ("short",))


def table2(fits):
    return v8.table2(fits, PROFILES)


def comparisons(block, model):
    if block == "joint":
        yield "control", model
        yield "short", model
        yield block, "start"
        yield block, "pre"
        if model == "semi":
            yield block, "shuffled"
            yield block, "unsup"
            yield "uniform", "semi"
            yield "sync", "semi"
    if block in QUARTETS and model == "semi":
        for name in MODELS[block].split()[1:]:
            if name != "unsup":
                yield block, name


def pair_rows(fits):
    return v10.pair_rows(fits, comparisons)


def factorial(fits):
    return v8.factorial(fits, {b: NEW for b in QUARTETS})


def trajectory(group, fit, key):
    """Match every step with the reported fit, independent of CSV row order."""
    ordered = sorted(group, key=lambda r: int(r["iteration"]))
    n = int(fit["steps"])
    if [int(r["iteration"]) for r in ordered] != list(range(1, n+1)):
        raise ValueError(f"Missing or duplicated step in {key}")
    steps = []
    last = float(fit["initial"])
    rec = None
    for r in ordered:
        step, gain, before, encoder, after, final_rec, prior = (
            float(r[k]) for k in ("step", "rec_gain", "before", "encoder", "after",
                                  "reconstruction", "prior_rec"))
        if not (0 < step <= 1 and isfinite(gain) and isclose(before, last)
                and 0 <= final_rec <= after <= encoder <= before
                and 0 <= prior <= before and (rec is None or prior == rec)
                and -1e-8 <= prior*(1-gain) <= encoder + 1e-8):
            raise ValueError(f"Invalid descent trace in {key}")
        last, rec = after, final_rec
        steps.append(step)
    if not (isclose(sum(steps), float(fit["step_sum"])) and isclose(last, float(fit["loss"]))
            and isclose(rec, float(fit["reconstruction"]))):
        raise ValueError(f"Trace and fit disagree in {key}")
    return tuple(steps)


def trace_rows(folder, fits):
    out = []
    for d in SHAPES:
        for i in NEW:
            traces, raw = {}, {}
            for b, (_, models) in BLOCKS.items():
                if b == "control":
                    continue
                groups = defaultdict(list)
                for r in read(folder / f"{d}_{b}_{i}.csv"):
                    if (r["dataset"], r["block"], int(r["seed"])) != (d, b, i):
                        raise ValueError(f"Incorrect step metadata for {d} {b} {i}")
                    groups[r["model"]].append(r)
                if set(groups) != set(models.split()).difference(FROZEN):
                    raise ValueError(f"Incomplete traces for {d} {b} {i}")
                for m, group in groups.items():
                    key = (d, b, i, m)
                    traces[b, m] = trajectory(group, fits[key], key)
                    raw[b, m] = sorted(group, key=lambda r: int(r["iteration"]))
            for model in ("unsup", "semi"):
                prefix = traces["joint", model][:2]
                fields = ("before", "encoder", "after", "rec_gain", "reconstruction")
                if (traces["short", model] != prefix or any(
                        a[k] != b[k] for k in fields for a, b in
                        zip(raw["short", model], raw["joint", model]))):
                    raise ValueError(f"Different prefix for short run in {d} {i} {model}")
            common = traces["sync", "semi"]
            full = traces["factor", "semi"]
            if full != traces["joint", "semi"] or len(common) != 3:
                raise ValueError(f"Failed full trajectory replay for {d} {i}")
            if any(traces["sync", m] != common for m in FACTOR.split()):
                raise ValueError(f"Unequal synchronized steps for {d} {i}")
            if len(full) != len(common) or any(a > b for a, b in zip(common, full)):
                raise ValueError(f"Unexpected synchronized step growth for {d} {i}")
            out.append(dict(dataset=d, seed=i, full_sum=sum(full), common_sum=sum(common),
                            reduced=int(full != common),
                            naturally_matched=int(all(traces["factor", m] == full
                                                      for m in FACTOR.split())),
                            **{f"step{j+1}": v for j, v in enumerate(common)}))
    return out


def effects(rows):
    """Report individual datasets and equal-weight averages, with strict wins."""
    for block in QUARTETS:
        for metric in SCORES + ("head_acc", "loss_reduction"):
            for d in (*SHAPES, "all"):
                group = [r for r in rows if r["block"] == block and r["metric"] == metric
                         and (d == "all" or d == r["dataset"])]
                yield dict(block=block, metric=metric, dataset=d, trials=len(group),
                           wins=sum(r["beats_both_singles"] for r in group),
                           **{k: mean(r[k] for r in group) for k in
                              ("full", "right_only", "left_only", "neither", "add_left",
                               "add_right", "both_minus_neither", "interaction")})


def synchronized_hidden(folder, reference):
    """Verify equal per-iteration steps as well as the masks and initial loss."""
    results = v8.held_rows(folder, NEW)
    for d in SHAPES:
        ref = {(int(x["seed"]), x["model"]): x for x in read(reference / (d + ".csv"))}
        steps = {}
        for x in read(folder / (d + ".csv")):
            i = int(x["seed"])
            r = ref[i, x["model"]]
            path = tuple(float(x[f"step{t}"]) for t in (1, 2, 3))
            if (any(x[k] != r[k] for k in ("hidden", "initial", "mean_fill_rmse", "observed_labels"))
                    or any(not 0 < step <= 1 for step in path)
                    or steps.setdefault(i, path) != path):
                raise ValueError(f"Inconsistent masked replay for {d} {i}")
    return results


def summarize(folder, out, held=None, control_held=None, timing=None, structure=None,
              sync_held=None):
    fits = load(folder)
    scores, contrasts = table2(fits), factorial(fits)
    reports = dict(fits=list(fits.values()), table2=scores, pairs=pair_rows(fits),
                   factorial=contrasts, effects=list(effects(contrasts)),
                   replication=v10.replay(fits, NEW), schedules=trace_rows(folder/"traces", fits))
    if held is not None:
        reports["hidden"] = v8.held_rows(held, NEW)
    if control_held is not None:
        if held is None:
            raise ValueError("--control-held requires --held")
        reports["hidden_control"] = v8.held_rows(control_held, NEW)
        reports["hidden_cross"] = v10.hidden_comparison(held, control_held, NEW)
    if sync_held is not None:
        if held is None:
            raise ValueError("--sync-held requires --held")
        reports["hidden_sync"] = synchronized_hidden(sync_held, held)
    if timing is not None:
        from v10_time import timing_rows
        reports["timing"] = timing_rows(timing, fits, NEW, 11)
    if structure is not None:
        from v10_structure import structure_rows
        reports["structure"] = structure_rows(structure, fits, seeds=NEW)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        write(out / (name + ".csv"), rows)
    print(len(fits), "groups of ten starts")
    for profile in PROFILES:
        group = [r for r in scores if r["profile"] == profile]
        print(profile, sum(r["meets"] for r in group), "/", len(group), "by seed",
              sum(r["count"] for r in group), "/", sum(r["seeds"] for r in group))
    for r in reports["effects"]:
        if r["dataset"] == "all" and r["metric"] == "acc":
            print(r["block"], "beats both single-side controls", r["wins"], "/", r["trials"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, default=Path("v11_results"))
    for flag in ("held", "control-held", "sync-held", "timing", "structure"):
        cli.add_argument("--" + flag, type=Path)
    summarize(**vars(cli.parse_args()))
