"""Run with python3 experiments/test_v10_summary.py."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import v10_summary as v10


def records(d="Y", b="joint", i=201, model="semi"):
    p, n, k = v10.SHAPES[d]
    decay = {"Y": .7, "AR": .5}.get(d, .3)
    rank = math.ceil(min(n, p)*decay)
    if model != "basis":
        rank = math.ceil(rank*decay)
    frozen = model in v10.FROZEN
    supervised = not frozen and model != "unsup"
    head = .5 if supervised else math.nan
    alpha = (100 if d in ("C", "O") and b != "control" else 10) if supervised else 0
    score = {"semi": .75, "fixed_left": .65, "fixed_right": .55}.get(model, .50)
    cost = (1 - score)*100
    row = dict(dataset=d, block=b, model=model, seed=i, n=n, classes=k,
               q=math.ceil(.1*n) if supervised else 0, alpha=alpha, decay=decay,
               rank=rank, damping={"O": 3, "C": .3, "Y": 1}.get(d, .1), pre_steps=13,
               steps=0 if frozen else 3, stop="frozen" if frozen else "budget",
               setup_s=0, pre_s=1, pre_cpu=1, fit_s=1, fit_cpu=1, eval_s=1,
               initial=100, loss=cost, reconstruction=cost, supervision=0,
               head_acc=head, head_macro=head, majority=head, coverage=head, drift=.10,
               step_sum=.1, chain_step_sum=0, chain_gain=0, reset_left=90,
               reset_right=95, reset_both=100, **dict.fromkeys(v10.SCORES, score))
    return [dict(row, repeat=j) for j in range(1, 11)]


class Checks(unittest.TestCase):
    def test_invalid_fit(self):
        key = ("Y", "joint", 201, "semi")
        for field, value in (("alpha", 0), ("damping", math.inf), ("head_macro", math.nan),
                             ("rank", 20), ("steps", 4), ("pre_steps", 26),
                             ("loss", math.nan), ("acc", math.nan), ("nmi", math.inf)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                v10.validate(key, [dict(r, **{field: value}) for r in records()])
        with self.assertRaises(ValueError):
            v10.validate(key, records()[:-1])
        with self.assertRaises(ValueError):
            v10.validate(key, [records()[0]]*10)

    def test_complete_study(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for d in v10.SHAPES:
                for b, (seeds, models) in v10.BLOCKS.items():
                    for seed in seeds:
                        rows = [r for m in models.split() for r in records(d, b, seed, m)]
                        v10.write(folder/f"{d}_{b}_{seed}.csv", rows)
            fits = v10.load(folder)
            self.assertEqual(len(fits), 630)
            self.assertEqual(len(v10.replay(fits)), 30)
            self.assertEqual(len(v10.table2(fits)), 180)
            contrasts = v10.pair_rows(fits)
            self.assertEqual(len(contrasts), 690)
            for r in contrasts:
                if r["control"] == "semi" and r["reference"] == "control" and r["dataset"] in ("O", "C"):
                    # Varying alpha makes the loss ratio inapplicable.
                    self.assertEqual(r["relative_loss_drop"], "")
                    self.assertEqual(r["cpu_ratio"], 1)
            effects = v10.factorial(fits)
            self.assertEqual(len(effects), 480)
            for r in effects:
                if r["metric"] != "head_acc":
                    self.assertAlmostEqual(r["interaction"], .05)
                    self.assertEqual(r["beats_both_singles"], 1)
            path = folder/"Y_factor_201.csv"
            rows = v10.read(path)
            # Keep the same mean but change two starts in opposite directions.
            changed = [x.copy() for x in rows]
            changed[0]["nmi"], changed[1]["nmi"] = .70, .80
            v10.write(path, changed)
            with self.assertRaisesRegex(ValueError, "clustering starts"):
                v10.load(folder)
            v10.write(path, [dict(r, initial=110) if r["model"] == "fixed_left" else r for r in rows])
            with self.assertRaisesRegex(ValueError, "initial loss"):
                v10.load(folder)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                v10.load(folder)

    def test_time_pairing(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fits = {}
            for d in v10.SHAPES:
                rows = []
                for t, i in enumerate(v10.NEW):
                    for j, block in enumerate(("control", "joint")):
                        for m in ("unsup", "semi"):
                            fits[d, block, i, m] = dict(initial="10", loss="7")
                            rows.append(dict(dataset=d, seed=i, model=m, version=j+9,
                                             order=1+(t+j)%2, initial=10, loss=7,
                                             pre_cpu=2-j, pre_s=2-j, fit_cpu=2-j, fit_s=2-j))
                path = folder/(d+".csv")
                v10.write(path, rows)
            from v10_time import timing_rows
            self.assertEqual([r["cpu_ratio"] for r in timing_rows(folder, fits)], [2]*10)
            rows[-1]["order"] = rows[-3]["order"]
            v10.write(path, rows)
            with self.assertRaisesRegex(ValueError, "timing replay"):
                timing_rows(folder, fits)

    def test_invalid_holdout(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"Y.csv"
            row = dict(dataset="Y", seed=201, model="semi", hidden=1000,
                       observed_labels=17, initial=100, loss=70, mean_fill_rmse=.3,
                       hidden_rmse=.25, hidden_mae=.2)
            for change in ({"seed": 161}, {"hidden_rmse": math.nan}, {"hidden": 999}):
                v10.write(path, [row] + [dict(row, model=x, **change)
                                       for x in v10.FACTOR.split()[1:]])
                with self.assertRaises(ValueError):
                    v10.held_rows(Path(tmp))


if __name__ == "__main__":
    unittest.main()
