"""Run with python3 experiments/test_v12_summary.py."""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_v11_summary import synthetic, history
from v10_time import timing_rows
import v12_summary as study
from v12_comparisons import figure2_rows, paired_rows


class Tests(unittest.TestCase):
    def test_paired_schedules(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trace = folder / "traces"
            trace.mkdir()
            for d in study.SHAPES:
                for b, (seeds, models) in study.BLOCKS.items():
                    for i in seeds:
                        name = f"{d}_{b}_{i}.csv"
                        study.write(folder / name, [r for m in models.split()
                                                   for r in synthetic(d, b, i, m)])
                        study.write(trace / name, [r for m in models.split()
                                                  for r in history(d, b, i, m)])
            fits = study.load(folder)
            self.assertEqual(len(fits), 900)
            self.assertEqual(len(study.table2(fits)), 150)
            panels = list(figure2_rows(fits, study.NEW))
            self.assertEqual(sum(r["plotted"] for r in panels if r["version"] == 12), 6)
            matched = list(paired_rows(fits, study.NEW))
            self.assertEqual(len(matched), 60)
            self.assertEqual(matched[0]["ties"], 30)
            self.assertEqual(matched[0]["delta"], 0)
            fits["Y", "joint", study.NEW[0], "semi"]["acc"] += .03
            changed = next(paired_rows(fits, study.NEW))
            self.assertAlmostEqual(changed["delta"], .001)
            self.assertAlmostEqual(changed["omit_min"], 0)
            self.assertAlmostEqual(changed["omit_max"], .03/24)
            self.assertEqual(changed["wins"], 1)
            fits["Y", "joint", study.NEW[0], "semi"]["acc"] -= .03
            pairs = study.pair_rows(fits)
            self.assertEqual(len(pairs), 900)
            self.assertEqual(sum(r["block"] == "sync" and r["reference"] == "sync11"
                                 for r in pairs), 30)
            effects = list(study.effects(study.factorial(fits)))
            self.assertEqual(len(effects), 192)
            schedules = study.trace_rows(trace, fits)
            self.assertEqual(len(schedules), 30)
            for row in schedules:
                self.assertEqual(row["control_common_sum"], row["common_sum"])
                self.assertEqual(row["control_naturally_matched"], 1)
            for block in ("sync11", "sync"):
                # Swap steps while retaining total movement and all losses.
                path = trace / f"Y_{block}_241.csv"
                rows = study.read(path)
                rows[0]["step"], rows[1]["step"] = rows[1]["step"], rows[0]["step"]
                study.write(path, rows)
                with self.subTest(block=block), self.assertRaisesRegex(ValueError, "Unequal"):
                    study.trace_rows(trace, fits)
                study.write(path, [r for m in study.MODELS[block].split()
                                   for r in history("Y", block, 241, m)])
            # Change an intermediate loss, leaving the start and endpoint intact.
            for block, msg in (("factor", "trajectory replay"), ("short", "prefix")):
                path = trace / f"Y_{block}_241.csv"
                rows = study.read(path)
                rows[0]["encoder"] = 98
                rows[0]["rec_gain"] = .02
                study.write(path, rows)
                with self.subTest(block=block), self.assertRaisesRegex(ValueError, msg):
                    study.trace_rows(trace, fits)
                study.write(path, [r for m in study.MODELS[block].split()
                                   for r in history("Y", block, 241, m)])
            (trace / "O_control_241.csv").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                study.trace_rows(trace, fits)

    def test_masked_steps(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ref = folder / "control"
            ref.mkdir()
            for d, (_, n, _) in study.SHAPES.items():
                rows = [dict(dataset=d, seed=i, model=m, observed_labels=math.ceil(.1*n),
                             hidden=110, initial=100, loss=50, mean_fill_rmse=.4,
                             hidden_rmse=.25, hidden_mae=.2)
                        for i in study.NEW for m in study.FACTOR.split()]
                path = folder / (d + ".csv")
                study.write(ref / path.name, rows)
                study.write(path, [dict(r, step1=.15, step2=.1, step3=.05) for r in rows])
            self.assertEqual(len(study.synchronized_hidden(folder, ref)), 90)
            rows = study.read(path)
            rows[1]["step1"] = .1
            study.write(path, rows)
            with self.assertRaisesRegex(ValueError, "masked replay"):
                study.synchronized_hidden(folder, ref)

    def test_three_way_timing(self):
        from itertools import permutations
        from v12_code_summary import timing_rows as three_way
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fits = {}
            for d in study.SHAPES:
                rows = []
                for i, order in zip(study.NEW, permutations((1, 2, 3))):
                    for pos, (profile, block, model) in zip(order, [
                            ("v11", "control", "semi"), ("joint", "joint", "semi"),
                            ("code", "joint", "code")]):
                        r = dict(dataset=d, seed=i, profile=profile, position=pos,
                                 initial="10", loss="5", cpu=1, wall=1)
                        rows.append(r)
                        fits[d, block, i, model] = r.copy()
                path = folder / (d + ".csv")
                study.write(path, rows)
            self.assertEqual(len(three_way(folder, fits, study.NEW)), 30)
            rows[0]["position"] = 2
            study.write(path, rows)
            with self.assertRaisesRegex(ValueError, "orders"):
                three_way(folder, fits, study.NEW)

    def test_timing_budget(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fits = {}
            for d in study.SHAPES:
                rows = []
                for t, i in enumerate(study.NEW):
                    for j, b in enumerate(("control", "joint", "short")):
                        version = 11 if b == "control" else 12
                        for m in ("unsup", "semi"):
                            fit = dict(initial="10", loss=str(j+2))
                            fits[d, b, i, m] = fit
                            rows.append(dict(dataset=d, seed=i, version=version,
                                             model="short_"+m if b == "short" else m,
                                             order=1+(t+version-11)%2, **fit,
                                             pre_cpu=1, pre_s=1, fit_cpu=3-j, fit_s=3-j))
                path = folder / (d + ".csv")
                study.write(path, rows)
            result = timing_rows(folder, fits, study.NEW, 12)
            self.assertEqual([r["control_to_short"] for r in result], [2]*10)
            self.assertEqual([r["v12_total_cpu"] for r in result], [3]*10)
            rows[-1]["version"] = 11
            study.write(path, rows)
            with self.assertRaisesRegex(ValueError, "timing trials"):
                timing_rows(folder, fits, study.NEW, 12)


if __name__ == "__main__":
    unittest.main()
