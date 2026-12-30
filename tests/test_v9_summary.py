"""Run with python3 experiments/test_v9_summary.py."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import v9_summary as v9


def records(d="Y", b="joint", i=181, model="semi"):
    p, n, k = v9.SHAPES[d]
    decay = .5 if d == "AR" else .3
    rank = math.ceil(min(n, p)*decay)
    if model != "basis":
        rank = math.ceil(rank*decay)
    frozen = model in v9.FROZEN
    supervised = not frozen and model != "unsup"
    head = .5 if supervised else math.nan
    alpha = (10 if b in ("control", "previous") else 100) if supervised else 0
    score = {"semi": .75, "fixed_left": .65, "fixed_right": .55}.get(model, .50)
    cost = (1 - score)*100
    row = dict(dataset=d, block=b, model=model, seed=i, n=n, classes=k,
               q=math.ceil(.1*n) if supervised else 0, alpha=alpha, decay=decay,
               rank=rank, damping=3 if d == "O" else .1, pre_steps=13,
               steps=0 if frozen else 4, stop="frozen" if frozen else "budget",
               setup_s=0, pre_s=1, pre_cpu=1, fit_s=1, fit_cpu=1, eval_s=1,
               initial=100, loss=cost, reconstruction=cost, supervision=0,
               head_acc=head, head_macro=head, majority=head, coverage=head, drift=.10,
               step_sum=.1, chain_step_sum=0, chain_gain=0, reset_left=90,
               reset_right=95, reset_both=100, **dict.fromkeys(v9.SCORES, score))
    return [dict(row, repeat=j) for j in range(1, 11)]


class Checks(unittest.TestCase):
    def test_invalid_fit(self):
        key = ("Y", "joint", 181, "semi")
        for field, value in (("alpha", 0), ("damping", math.inf), ("head_macro", math.nan),
                             ("rank", 20), ("steps", 11), ("pre_steps", 33),
                             ("loss", math.nan), ("acc", math.nan), ("nmi", math.inf)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                v9.validate(key, [dict(r, **{field: value}) for r in records()])
        with self.assertRaises(ValueError):
            v9.validate(key, records()[:-1])
        with self.assertRaises(ValueError):
            v9.validate(key, [records()[0]]*10)

    def test_complete_study(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for d in v9.SHAPES:
                for b, (seeds, models) in v9.BLOCKS.items():
                    for seed in seeds:
                        rows = [r for m in models.split() for r in records(d, b, seed, m)]
                        v9.write(folder/f"{d}_{b}_{seed}.csv", rows)
            fits = v9.load(folder)
            self.assertEqual(len(fits), 720)
            self.assertEqual(len(v9.replay(fits)), 30)
            self.assertEqual(len(v9.table2(fits)), 180)
            contrasts = v9.pair_rows(fits)
            self.assertEqual(len(contrasts), 870)
            for r in contrasts:
                if r["control"] == "semi" and r["reference"] == "control" and r["block"] != "previous":
                    # Varying alpha makes the loss ratio inapplicable.
                    self.assertEqual(r["relative_loss_drop"], "")
                    self.assertEqual(r["cpu_ratio_excluding_graph"], 1)
            effects = v9.factorial(fits)
            self.assertEqual(len(effects), 720)
            for r in effects:
                if r["metric"] != "head_acc":
                    self.assertAlmostEqual(r["interaction"], .05)
                    self.assertEqual(r["beats_both_singles"], 1)
            path = folder/"Y_factor_181.csv"
            rows = v9.read(path)
            # Keep the same mean but change two starts in opposite directions.
            changed = [x.copy() for x in rows]
            changed[0]["nmi"], changed[1]["nmi"] = .70, .80
            v9.write(path, changed)
            with self.assertRaisesRegex(ValueError, "clustering starts"):
                v9.load(folder)
            v9.write(path, [dict(r, initial=110) if r["model"] == "fixed_left" else r for r in rows])
            with self.assertRaisesRegex(ValueError, "initial loss"):
                v9.load(folder)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                v9.load(folder)

    def test_time_pairing(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fits = {}
            for d in v9.SHAPES:
                rows = []
                for t, i in enumerate(v9.NEW):
                    for j, block in enumerate(("previous", "joint")):
                        fits[d, block, i, "semi"] = dict(initial="10", loss="7")
                        rows.append(dict(dataset=d, seed=i, version=j+8, order=1+(t+j)%2,
                                         initial=10, loss=7, cpu=2-j, wall=4-j,
                                         extra_cpu=.5, polished=5))
                path = folder/(d+".csv")
                v9.write(path, rows)
            self.assertEqual([r["cpu_ratio"] for r in v9.timing_rows(folder, fits)], [2]*30)
            rows[-1]["order"] = rows[-2]["order"]
            v9.write(path, rows)
            with self.assertRaisesRegex(ValueError, "timing replay"):
                v9.timing_rows(folder, fits)

    def test_invalid_holdout(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"Y.csv"
            row = dict(dataset="Y", seed=181, model="semi", hidden=1000,
                       observed_labels=17, initial=100, loss=70, mean_fill_rmse=.3,
                       hidden_rmse=.25, hidden_mae=.2)
            for change in ({"seed": 161}, {"hidden_rmse": math.nan}, {"hidden": 999}):
                v9.write(path, [row] + [dict(row, model=x, **change)
                                       for x in v9.FACTOR.split()[1:]])
                with self.assertRaises(ValueError):
                    v9.held_rows(Path(tmp))


if __name__ == "__main__":
    unittest.main()
