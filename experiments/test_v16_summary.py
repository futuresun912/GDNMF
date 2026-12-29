"""Reject incomplete sweeps, inconsistent paths and altered label-free starts."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import v16_summary as summary


class Audit(unittest.TestCase):
    def setUp(self):
        self.paths = {("Y", b, 601, m): (.1, .1, .1)
                      for b, names in summary.BLOCKS.items() for m in names.split()}
        self.fits = {k: dict(initial=10) for k in self.paths}
        self.rows = {b: [dict(model=m, repeat=i, acc=.7, block=b, fit_s=j)
                         for m in names.split() for i in range(1, 11)]
                     for j, (b, names) in enumerate(summary.BLOCKS.items())}

    def check(self):
        def read(p):
            return self.rows[p.stem.split("_")[1]]
        with patch.object(summary, "SHAPES", ("Y",)), patch.object(summary, "SEEDS", (601,)), \
                patch.object(summary, "read", read):
            return list(summary.schedules(Path("."), self.fits, self.paths))

    def test_different_clocks_and_paths(self):
        self.assertEqual(len(self.check()), 2)
        self.paths["Y", "sync16", 601, "fixed_left"] = (.1, .1, .08)
        with self.assertRaises(ValueError):
            self.check()
        for model in summary.FACTOR.split():
            self.paths["Y", "sync16", 601, model] = (.1, .1, .08)
        self.assertEqual(self.check()[1]["same_path"], 0)

    def test_last_sweep_tolerance(self):
        self.rows["full16"][10]["stop"] = "tolerance"
        self.rows["sync16"][0]["stop"] = "budget"
        self.assertEqual(len(self.check()), 2)

    def test_constant_pair_differences(self):
        fits = {(d, b, seed, "semi"): dict.fromkeys(summary.SCORES, x)
                for d in summary.SHAPES for seed in summary.SEEDS
                for b, x in [("ref15", .25), ("full16", .5)]}
        for row in summary.intervals(fits, 80):
            self.assertEqual((row["low"], row["high"], row["delta"]), (.25, .25, .25))

    def test_invalid_clock(self):
        for fit in self.fits.values():
            fit.update(pre_cpu=0, fit_cpu=0)
        with patch.object(summary, "SHAPES", ("Y",)), patch.object(summary, "SEEDS", (601,)):
            with self.assertRaisesRegex(ValueError, "Nonpositive"):
                list(summary.costs(self.fits))

    def test_unequal_initial_objective(self):
        self.fits["Y", "full16", 601, "feature"]["initial"] += .01
        with self.assertRaises(ValueError):
            self.check()

    def test_cross(self):
        rows = [dict(profile=v, model=m, repeat=j, seed=601, step1=.1, step2=.1, step3=.1,
                     initial=10, loss=5, **dict.fromkeys(summary.SCORES, .5))
                for v in summary.PROFILES for m in summary.FACTOR.split() for j in range(1, 11)]
        with TemporaryDirectory() as tmp, patch.object(summary, "SEEDS", (601,)):
            folder = Path(tmp)
            fits = {(d, "ref15", 601, "semi"): dict(initial=10) for d in ("O", "Y")}
            for d in ("O", "Y"):
                summary.write(folder/f"{d}_601.csv", rows)
            tables = summary.cross_tables(folder, fits)
            self.assertEqual(len(tables["cross_fits"]), 16)
            for change in (dict(step1=.2), dict(seed=602), dict(profile="v16"), dict(repeat=2),
                           dict(acc=.9), dict(initial=20), dict(loss=-1)):
                summary.write(folder/"Y_601.csv", [dict(rows[0], **change)]+rows[1:])
                with self.assertRaises(ValueError):
                    summary.cross_tables(folder, fits)

    def test_bound(self):
        def records(d, i):
            return [dict(profile=v, seed=i, repeat=j, dataset=d, position=1+k if i%2 else 2-k,
                         refs=256 if k else summary.SHAPES[d][1], initial=10, loss=5, fit_cpu=1,
                         fit_s=1, **dict.fromkeys(summary.SCORES, .7))
                    for k, v in enumerate(("joint", "bounded")) for j in range(1, 11)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for d in ("O", "C"):
                for i in (621, 622):
                    summary.write(folder/f"{d}_{i}.csv", records(d, i))
            self.assertEqual(len(summary.budget_tables(folder, None)), 4)
            for change in (dict(seed=622), dict(loss=11), dict(position=2), dict(refs=250),
                           dict(fit_cpu=0), dict(fit_s="nan")):
                group = records("O", 621)
                summary.write(folder/"O_621.csv", [dict(group[0], **change)]+group[1:])
                with self.assertRaises(ValueError):
                    summary.budget_tables(folder, None)

    def test_offsetting_errors(self):
        for block in ("sync16", "full16"):
            with self.subTest(block=block):
                self.rows[block][0]["acc"] = .75
                self.rows[block][1]["acc"] = .65
                with self.assertRaises(ValueError):
                    self.check()
                self.rows[block][0]["acc"] = self.rows[block][1]["acc"] = .7


if __name__ == "__main__":
    unittest.main()
