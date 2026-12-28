"""Validate V12 paired trials, including synchronized freezes for both solvers."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import v8_summary as v8
import v10_summary as v10
from v8_summary import FACTOR, FROZEN, SCORES, SHAPES, read, write
from v11_summary import trajectory, validate
from v12_comparisons import figure2_rows, paired_rows

NEW = tuple(range(241, 247))
MODELS = {
    "joint": "pre start unsup semi shuffled code steady",
    "control": FACTOR + " unsup feature basis",
    "factor": FACTOR + " feature basis",
    "sync11": FACTOR,
    "sync": FACTOR,
    "short": "unsup semi",
}
BLOCKS = {b: (NEW, s) for b, s in MODELS.items()}
QUARTETS = ("control", "factor", "sync11", "sync")
PROFILES = {b: (b, NEW) for b in ("joint", "control", "short")}
PROFILES.update(joint_first=("joint", NEW[:3]), joint_extra=("joint", NEW[3:]))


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
            yield block, "code"
            yield block, "steady"
            yield block, "unsup"
            yield "sync", model
    if block == "sync" and model == "semi":
        # Schedules are shared within, not between, solver versions.
        yield "sync11", model
    if block in QUARTETS and model == "semi":
        for name in MODELS[block].split()[1:]:
            if name != "unsup":
                yield block, name


def pair_rows(fits):
    return v10.pair_rows(fits, comparisons)


def factorial(fits):
    return v8.factorial(fits, {b: NEW for b in QUARTETS})


def _schedule(traces, ordinary, sync, d, i):
    common = traces[sync, "semi"]
    full = traces[ordinary, "semi"]
    if any(traces[sync, m] != common for m in FACTOR.split()):
        raise ValueError(f"Unequal synchronized steps for {d} {i} {sync}")
    if any(a > b for a, b in zip(common, full)):
        raise ValueError(f"Unexpected synchronized step growth for {d} {i} {sync}")
    return dict(full_sum=sum(full), common_sum=sum(common), reduced=int(full != common),
                naturally_matched=int(all(traces[ordinary, m] == full for m in FACTOR.split())),
                **{f"step{j+1}": v for j, v in enumerate(common)})


def trace_rows(folder, fits):
    """Check each trajectory and record both schedules in one row per paired seed."""
    expected = {f"{d}_{b}_{i}.csv" for d in SHAPES for b in MODELS for i in NEW}
    found = {p.name for p in folder.glob("*.csv")}
    if expected != found:
        raise ValueError(f"Missing or unexpected traces: {sorted(expected ^ found)}")
    out = []
    for d in SHAPES:
        for i in NEW:
            traces, paths = {}, {}
            for b, models in MODELS.items():
                groups = defaultdict(list)
                for r in read(folder / f"{d}_{b}_{i}.csv"):
                    if (r["dataset"], r["block"], int(r["seed"])) != (d, b, i):
                        raise ValueError(f"Incorrect step metadata for {d} {b} {i}")
                    groups[r["model"]].append(r)
                if set(groups) != set(models.split()).difference(FROZEN):
                    raise ValueError(f"Incomplete traces for {d} {b} {i}")
                for m, group in groups.items():
                    key = (d, b, i, m)
                    steps = trajectory(group, fits[key], key)
                    if len(steps) != (2 if b == "short" else 3):
                        raise ValueError(f"Incorrect step count for {key}")
                    traces[b, m] = steps
                    fields = ("step", "before", "prior_rec", "encoder", "after",
                              "rec_gain", "reconstruction")
                    paths[b, m] = [tuple(float(r[k]) for k in fields)
                                   for r in sorted(group, key=lambda r: int(r["iteration"]))]
            for model in ("unsup", "semi"):
                if paths["short", model] != paths["joint", model][:2]:
                    raise ValueError(f"Different prefix for short run in {d} {i} {model}")
            if paths["factor", "semi"] != paths["joint", "semi"]:
                raise ValueError(f"Failed full trajectory replay for {d} {i}")
            current = _schedule(traces, "factor", "sync", d, i)
            previous = _schedule(traces, "control", "sync11", d, i)
            out.append(dict(dataset=d, seed=i, **current,
                            **{"control_" + k: v for k, v in previous.items()}))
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
              sync_held=None, sync_control_held=None, depth=None, scaling=None, confirmation=None, code_check=None):
    fits = load(folder)
    scores, contrasts = table2(fits), factorial(fits)
    reports = dict(fits=list(fits.values()), table2=scores, pairs=pair_rows(fits),
                   factorial=contrasts, effects=list(effects(contrasts)),
                   replication=v10.replay(fits, NEW), schedules=trace_rows(folder/"traces", fits))
    reports["figure2"] = list(figure2_rows(fits, NEW))
    reports["stability"] = list(paired_rows(fits, NEW))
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
    if sync_control_held is not None:
        if control_held is None:
            raise ValueError("--sync-control-held requires --control-held")
        reports["hidden_sync_control"] = synchronized_hidden(sync_control_held, control_held)
    if timing is not None:
        from v10_time import timing_rows
        reports["timing"] = timing_rows(timing, fits, NEW, 12)
    if structure is not None:
        from v10_structure import structure_rows
        reports["structure"] = structure_rows(structure, fits, seeds=NEW, include_ten=True)
    if depth is not None:
        from v12_diagnostics import depth_rows
        reports["depth"] = depth_rows(depth, fits, NEW)
    if scaling is not None:
        from v12_diagnostics import scaling_rows
        reports["kernel"], reports["bounded"] = scaling_rows(scaling, fits, NEW)
    out.mkdir(parents=True, exist_ok=True)
    if confirmation is not None:
        from v12_diagnostics import confirmation_rows
        reports["confirmation"] = confirmation_rows(confirmation)
    if code_check is not None:
        from v12_code_summary import check
        reports.update(check(code_check, fits, NEW))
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
    cli.add_argument("--out", type=Path, default=Path("v12_results"))
    for flag in ("held", "control-held", "sync-held", "sync-control-held",
                 "timing", "structure", "depth", "scaling", "confirmation", "code-check"):
        cli.add_argument("--" + flag, type=Path)
    summarize(**vars(cli.parse_args()))
