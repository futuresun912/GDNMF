"""Validate the complete graph-free V9 study and summarize paired effects."""
import argparse
import math
from pathlib import Path

import v8_summary as v8
from v8_summary import FACTOR, FROZEN, SCORES, SHAPES, TIMES, read, write

NEW = tuple(range(181, 187))
BLOCKS = {
    "joint": (NEW, "pre start unsup semi shuffled"),
    "control": (NEW, "unsup semi"),
    "factor": (NEW, FACTOR + " feature basis"),
    "matched": (NEW, FACTOR + " shuffled unsup"),
    "previous": (NEW, FACTOR + " unsup"),
}
QUARTETS = ("factor", "matched", "previous")
PROFILES = {b: (b, NEW) for b in ("joint", "control", "matched", "previous")}
PROFILES.update(joint_first=("joint", NEW[:3]), joint_extra=("joint", NEW[3:]))


def validate(key, rows):
    d, block, _, model = key
    p, n, _ = SHAPES[d]
    row = rows[0]
    decay, alpha, damping = (float(row[k]) for k in ("decay", "alpha", "damping"))
    supervised = model not in FROZEN and model != "unsup"
    legacy = block in ("control", "matched")
    if not (decay in (.3, .4, .5, .6, .7) and 0 < damping < math.inf
            and (alpha in (10, 100) if supervised else alpha == 0)):
        raise ValueError(f"Unexpected configuration for {key}")
    if legacy and (decay != (.5 if d == "AR" else .3)
                   or damping != (3 if d == "O" else .1)):
        raise ValueError(f"Expected V8 pretraining for {key}")
    if block in ("control", "previous") and supervised and alpha != 10:
        raise ValueError(f"Expected V8 supervision for {key}")
    rank = math.ceil(min(n, p) * decay)
    if model != "basis":
        rank = math.ceil(rank * decay)
    config = dict(decay=decay, rank=rank, damping=damping, alpha=alpha)
    fit = v8.validate(key, rows, config=config, max_pre=13 if legacy else 32,
                      max_steps=4 if block in ("control", "previous") else 10)
    for k in ("head_acc", "head_macro", "majority", "coverage"):
        value = float(row[k])
        if not (0 <= value <= 1 if supervised else math.isnan(value)):
            raise ValueError(f"Invalid {k} in {key}")
    if model in FROZEN:
        if int(row["steps"]) or row["stop"] != "frozen":
            raise ValueError(f"Expected frozen representation for {key}")
    elif not (float(row["initial"]) > 0 and float(row["pre_cpu"]) + float(row["fit_cpu"]) > 0):
        raise ValueError(f"Invalid initial objective or CPU time for {key}")
    return fit


def load(folder):
    expected = {f"{d}_{b}_{i:03}.csv" for d in SHAPES
                for b, (seeds, _) in BLOCKS.items() for i in seeds}
    found = {p.name for p in folder.glob("*.csv")}
    if expected != found:
        raise ValueError(f"Missing or unexpected runs: {sorted(expected ^ found)}")

    # Check all individual starts as well as the means in replay(). Opposite
    # errors can cancel when two reports are compared only after averaging.
    starts = {}

    def check(key, rows):
        result = validate(key, rows)
        d, b, i, model = key
        if b in ("joint", "factor") and model == "semi":
            values = {int(r["repeat"]): tuple(float(r[k]) for k in SCORES) for r in rows}
            if starts.setdefault((d, i), values) != values:
                raise ValueError(f"Inconsistent replay of clustering starts for {key}")
        return result

    fits = v8.load(folder, blocks=BLOCKS, validator=check)
    for d in SHAPES:
        for i in NEW:
            for b, (_, models) in BLOCKS.items():
                a = fits[d, b, i, "semi"]
                for name in models.split():
                    c = fits[d, b, i, name]
                    fields = ["decay", "damping", "pre_steps"]
                    if int(c["q"]):
                        fields.append("alpha")
                        control = fits[d, "control", i, "semi"]
                        if any(c[k] != control[k] for k in ("majority", "coverage")):
                            raise ValueError(f"Unpaired label diagnostics in {d} {b} {i} {name}")
                    if name.startswith("fixed_"):
                        fields.extend(["rank", "initial"])
                    if any(float(c[k]) != float(a[k]) for k in fields):
                        raise ValueError(f"Unmatched configuration or initial loss in {d} {b} {i} {name}")
            for b, other in (("matched", "control"), ("joint", "previous")):
                for m in ("semi", "unsup"):
                    a, c = (fits[d, col, i, m] for col in (b, other))
                    keys = ["pre_steps", "decay", "rank", "damping"]
                    if float(a["alpha"]) == float(c["alpha"]):
                        keys.append("initial")
                    if any(a[k] != c[k] for k in keys):
                        raise ValueError(f"Different starting states in {d} {i} {b} {other}")
    replay(fits)
    return fits


def table2(fits):
    return v8.table2(fits, PROFILES)


def replay(fits):
    rows = []
    keys = SCORES + ("initial", "loss", "reconstruction", "supervision", "head_acc", "head_macro",
                     "drift", "alpha", "decay", "rank", "damping", "pre_steps", "steps",
                     "step_sum", "chain_step_sum", "chain_gain")
    for d in SHAPES:
        for i in NEW:
            a, c = (fits[d, b, i, "semi"] for b in ("joint", "factor"))
            delta = max(abs(float(a[k]) - float(c[k])) for k in keys)
            if delta or a["stop"] != c["stop"]:
                raise ValueError(f"Different joint and factor replays for {d} {i}")
            rows.append(dict(dataset=d, seed=i, first="joint", repeat="factor", max_difference=delta))
    return rows


def comparisons(b, model):
    if b == "joint":
        yield b, "start"
        yield b, "pre"
        yield "matched", model
        yield "previous", model
    if b == "previous":
        yield "control", model
    if b in ("joint", "matched"):
        yield "control", model
        if model == "semi":
            yield b, "shuffled"
            yield b, "unsup"
    if b in QUARTETS and model == "semi":
        for name in FACTOR.split()[1:]:
            yield b, name
        if b == "factor":
            yield b, "feature"
            yield b, "basis"


def pair_rows(fits):
    pairs = []
    for (d, b, i, model), a in fits.items():
        if model not in ("semi", "unsup"):
            continue
        for ref, name in comparisons(b, model):
            c = fits[d, ref, i, name]
            head = drop = ratio = ""
            if int(a["q"]) and int(c["q"]):
                head = float(a["head_acc"]) - float(c["head_acc"])
            if name not in FROZEN and name != "shuffled":
                # Costs remain comparable even when training weights differ.
                ratio = ((float(c["pre_cpu"]) + float(c["fit_cpu"])) /
                         (float(a["pre_cpu"]) + float(a["fit_cpu"])))
                if float(a["alpha"]) == float(c["alpha"]) and float(c["loss"]) > 0:
                    drop = 1 - float(a["loss"]) / float(c["loss"])
            pairs.append(dict(dataset=d, block=b, seed=i, model=model, reference=ref, control=name,
                              **{k: a[k] - c[k] for k in SCORES}, head_acc=head,
                              relative_loss_drop=drop, cpu_ratio_excluding_graph=ratio))
    return pairs


def factorial(fits):
    return v8.factorial(fits, {b: NEW for b in QUARTETS})


def held_rows(folder):
    return v8.held_rows(folder, NEW)


def hidden_comparison(folder, previous):
    """Match masks and initial objectives before contrasting two optimizers."""
    result = []
    for d in SHAPES:
        def collect(source):
            return {(int(r["seed"]), r["model"]): r for r in read(source/(d+".csv"))}
        new, old = collect(folder), collect(previous)
        for i in NEW:
            for model in FACTOR.split():
                a, b = new[i, model], old[i, model]
                fields = ("hidden", "observed_labels", "initial", "mean_fill_rmse")
                if any(a[k] != b[k] for k in fields):
                    raise ValueError(f"Unmatched hidden-entry trial for {d} {i} {model}")
                result.append(dict(dataset=d, seed=i, model=model,
                                   rmse=float(a["hidden_rmse"]), previous=float(b["hidden_rmse"]),
                                   improvement=float(b["hidden_rmse"])-float(a["hidden_rmse"])))
    return result


def decoder_rows(folder, fits):
    rows = []
    for d in SHAPES:
        raw = read(folder/(d+".csv"))
        if sorted(int(r["seed"]) for r in raw) != list(NEW):
            raise ValueError(f"Invalid decoder trials for {d}")
        for r in raw:
            i = int(r["seed"])
            new = fits[d, "joint", i, "semi"]
            old = fits[d, "control", i, "semi"]
            a, b = float(r["base"]), float(r["polished"])
            if r["dataset"] != d or a != float(new["loss"]) or not 0 <= b <= a < math.inf:
                raise ValueError(f"Decoder objective mismatch in {d} {i}")
            if not 0 <= int(r["fallbacks"]) <= int(new["steps"]):
                raise ValueError(f"Invalid fallback count in {d} {i}")
            for k in ("pre_cpu", "fit_cpu", "polish_cpu", "first_rec_norm", "first_sup_norm"):
                if not 0 <= float(r[k]) < math.inf:
                    raise ValueError(f"Invalid decoder diagnostic in {d} {i}")
            # Use the extra cost from the replay and the original paired study clocks.
            old_cpu = float(old["pre_cpu"]) + float(old["fit_cpu"])
            new_cpu = float(new["pre_cpu"]) + float(new["fit_cpu"])
            rows.append(dict(r, v8_loss=old["loss"], relative_drop=1-b/a,
                             estimated_cpu_ratio=old_cpu/(new_cpu+float(r["polish_cpu"]))))
    return rows


def timing_rows(folder, fits):
    """Validate both loss replays before pairing the speed measurements."""
    rows = []
    for d in SHAPES:
        data = read(folder/(d+".csv"))
        if len(data) != 2*len(NEW):
            raise ValueError(f"Incomplete timing trials in {d}")
        pairs = {(int(r["seed"]), int(r["version"])): r for r in data}
        for t, i in enumerate(NEW):
            a, b = pairs[i, 8], pairs[i, 9]
            for j, (r, block) in enumerate(((a, "previous"), (b, "joint"))):
                fit = fits[d, block, i, "semi"]
                if (r["dataset"] != d or int(r["order"]) != 1+(t+j) % 2
                        or any(r[k] != fit[k] for k in ("initial", "loss"))
                        or not 0 < float(r["polished"]) <= float(r["loss"])
                        or any(not 0 < float(r[k]) < math.inf for k in ("cpu", "wall", "extra_cpu"))):
                    raise ValueError(f"Unmatched timing replay in {d} {i} {block}")
            rows.append(dict(dataset=d, seed=i, v8_cpu=a["cpu"], v9_cpu=b["cpu"],
                             cpu_ratio=float(a["cpu"])/float(b["cpu"]),
                             wall_ratio=float(a["wall"])/float(b["wall"]),
                             polished_cpu_ratio=(float(a["cpu"])+float(a["extra_cpu"])) /
                                                (float(b["cpu"])+float(b["extra_cpu"])),
                             v8_polished=a["polished"], v9_polished=b["polished"]))
    return rows


def mask_rows(held, previous, new_dir, old_dir):
    """Pair the optional W updates and verify both against unmodified fits."""
    rows = []
    for d in SHAPES:
        def collect(raw, extra, profile):
            original = {int(r["seed"]): r for r in read(raw/(d+".csv")) if r["model"] == "semi"}
            values = read(extra/(d+".csv"))
            if sorted(int(r["seed"]) for r in values) != list(NEW):
                raise ValueError(f"Bad masked decoder seeds in {d}")
            for r in values:
                i = int(r["seed"])
                base = original[i]
                if (r["dataset"] != d or r["profile"] != profile
                        or r["hidden"] != base["hidden"] or r["before"] != base["hidden_rmse"]
                        or r["loss"] != base["loss"]
                        or not 0 <= float(r["polished"]) <= float(r["loss"])
                        or not 0 <= float(r["after"]) < math.inf):
                    raise ValueError(f"Unmatched masked decoder replay in {d} {i} {profile}")
            return {int(r["seed"]): r for r in values}
        a = collect(held, new_dir, "joint")
        b = collect(previous, old_dir, "previous")
        for i in NEW:
            rows.append(dict(dataset=d, seed=i, hidden=a[i]["hidden"],
                             v8_before=b[i]["before"], v8_after=b[i]["after"],
                             v9_before=a[i]["before"], v9_after=a[i]["after"],
                             improvement=float(b[i]["after"])-float(a[i]["after"])))
    return rows


def summarize(folder, out, held=None, previous_held=None, decoder=None, timing=None,
              mask_decoder=None):
    fits = load(folder)
    scores, checks = table2(fits), replay(fits)
    reports = dict(fits=list(fits.values()), table2=scores, pairs=pair_rows(fits),
                   factorial=factorial(fits), replication=checks)
    if held is not None:
        reports["hidden"] = held_rows(held)
    if previous_held is not None:
        if held is None:
            raise ValueError("--previous-held requires --held")
        reports["hidden_previous"] = held_rows(previous_held)
        reports["hidden_cross"] = hidden_comparison(held, previous_held)
    if decoder is not None:
        reports["decoder"] = decoder_rows(decoder, fits)
    if timing is not None:
        reports["timing"] = timing_rows(timing, fits)
    if mask_decoder is not None:
        if previous_held is None:
            raise ValueError("--mask-decoder requires both masking directories")
        reports["mask_decoder"] = mask_rows(held, previous_held, *mask_decoder)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        write(out / (name + ".csv"), rows)
    print(len(fits), "groups of ten starts")
    for profile in PROFILES:
        group = [r for r in scores if r["profile"] == profile]
        print(profile, sum(r["meets"] for r in group), "/", len(group), "by seed",
              sum(r["count"] for r in group), "/", sum(r["seeds"] for r in group))
    print("Max absolute replay difference", max(r["max_difference"] for r in checks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, default=Path("v9_results"))
    cli.add_argument("--held", type=Path, help="Optional v9_holdout CSV directory")
    cli.add_argument("--previous-held", type=Path, help="V8 refinement on V9 starts")
    cli.add_argument("--decoder", type=Path, help="Optional W-only HALS trials")
    cli.add_argument("--timing", type=Path, help="Optional alternating V8/V9 timing trials")
    cli.add_argument("--mask-decoder", type=Path, nargs=2, metavar=("V9", "V8"),
                     help="Decoder RMSE directories in joint, previous order")
    args = cli.parse_args()
    summarize(args.folder, args.out, args.held, args.previous_held, args.decoder, args.timing,
              args.mask_decoder)
