"""Regression tests for paired V18 inference, center checks and timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import v18_summary as study


class Freeze(unittest.TestCase):
    def test_intervals_and_stronger_side_by_seed(self):
        sync = ("sync17", "sync18")
        rows = [dict(dataset=d, block=b, seed=i, metric=k,
                     full=(.75 if b == "sync18" else .625)+offset,
                     right_only=(.75 if i == 1 else .25)+offset,
                     left_only=(.5 if i == 1 else .875)+offset, neither=.25+offset)
                for d, offset in (("Y", 0), ("O", -.25)) for i in (1, 2)
                for k in study.SCORES for b in sync]
        with patch.object(study, "SHAPES", ("Y", "O")), patch.object(study, "SEEDS", (1, 2)):
            results = list(study.freeze_pairs(rows, sync, replay=True, resamples=200))
        y = {r["control"]: r for r in results
             if r["metric"] == "acc" and r["block"] == "sync18" and r["dataset"] == "Y"}
        self.assertEqual(y["fixed_left"]["delta"], .25)
        self.assertEqual(y["fixed_right"]["delta"], .0625)
        self.assertEqual(y["fixed_both"]["wins"], 2)
        s = y["stronger"]
        self.assertEqual((s["delta"], s["wins"], s["ties"]), (-.0625, 0, 1))
        self.assertEqual((s["low"], s["high"]), (-.125, 0))
        for r in results:
            if r["control"] == "sync17":
                self.assertEqual((r["low"], r["delta"], r["high"]), (.125, .125, .125))
            if r["dataset"] == "all":
                self.assertEqual(r["trials"], 4)

    def test_change_uses_each_versions_own_stronger_side(self):
        sync = ("sync17", "sync18")
        rows = []
        # Both solvers score .75. Only the controls and their ordering change.
        for b, right, left in [(sync[0], .875, .5), (sync[1], .5, .625)]:
            for i in (1, 2):
                for metric in study.SCORES:
                    rows.append(dict(dataset="Y", block=b, seed=i, metric=metric,
                                     full=.75, right_only=right, left_only=left, neither=.25))
        with patch.object(study, "SHAPES", ("Y",)), patch.object(study, "SEEDS", (1, 2)):
            results = study.freeze_pairs(rows, sync, replay=True, resamples=100)
            change = {r["control"]: r for r in results
                      if r["metric"] == "acc" and r["block"] == "change" and r["dataset"] == "all"}
        s = change["stronger"]
        self.assertEqual((s["full"], s["reference"], s["delta"]), (.125, -.125, .25))
        self.assertEqual((s["low"], s["high"], s["wins"]), (.25, .25, 2))
        self.assertEqual(change["fixed_left"]["delta"], .375)
        self.assertEqual(change["fixed_right"]["delta"], -.125)
        self.assertEqual(change["fixed_both"]["ties"], 2)

    def test_stratified_bootstrap(self):
        # Constant within each dataset, zero on average. A pooled bootstrap
        # would incorrectly produce a nonzero-width interval.
        with patch.object(study, "SEEDS", (1, 2, 3)):
            draws = study.draws(2, 100)
        self.assertTrue(all(sum(take([1, 1, 1, -1, -1, -1])) == 0 for take in draws))

    def test_attribution_checks_both_quartets(self):
        sync = ("sync17", "sync18")
        fits = {("Y", b, 801, m): dict(initial="8", loss="4", steps="3", step_sum=".3",
                                       **dict.fromkeys(study.SCORES, .5))
                for b in sync for m in study.FACTOR.split()}
        rows = study.attribution(fits, [801], blocks=sync)
        self.assertEqual({r["block"] for r in rows}, set(sync))
        fits["Y", "sync18", 801, "fixed_both"]["initial"] = "10"
        with self.assertRaises(ValueError):
            study.attribution(fits, [801], blocks=sync)


class Replay(unittest.TestCase):
    def test_both_versions_share_ids_and_replay_own_loss(self):
        sync = ("sync17", "sync18")
        with TemporaryDirectory() as tmp, patch.object(study, "SHAPES", {"Y": (8, 10, 2)}), \
                patch.object(study, "SEEDS", (801,)):
            folder = Path(tmp)
            fits = {}
            for b, loss in zip(sync, (5, 7)):
                rows = [dict(dataset="Y", seed=801, model=m, repeat=j, centers=f"{j} {j%10+1}",
                             loss=loss, **dict.fromkeys(study.SCORES, .5))
                        for m in study.FACTOR.split() for j in range(1, 11)]
                for m in study.FACTOR.split():
                    fits["Y", b, 801, m] = dict(loss=str(loss))
                path = folder/f"Y_{b}_801.csv"
                study.write(path, rows)
            updated = study.matched_centers(folder, fits, sync)
            self.assertEqual(set(updated), set(fits))
            self.assertEqual(updated["Y", "sync18", 801, "semi"]["acc"], .5)
            # Consistent within V18, inconsistent across versions.
            study.write(path, [dict(r, centers="2 1") if r["repeat"] == 1 else r for r in rows])
            with self.assertRaisesRegex(ValueError, "center IDs"):
                study.matched_centers(folder, fits, sync)
            for change in (dict(centers="1 1"), dict(centers="1 11"), dict(repeat=2),
                           dict(model="unexpected"), dict(acc=.9), dict(loss=5)):
                study.write(path, [dict(rows[0], **change)]+rows[1:])
                with self.assertRaises(ValueError):
                    study.matched_centers(folder, fits, sync)
            study.write(path, [dict(r, loss=5) for r in rows])
            with self.assertRaisesRegex(ValueError, "loss"):
                study.matched_centers(folder, fits, sync)

    def test_median_of_paired_ratios(self):
        def clock(t):
            return dict(fit_cpu=t, fit_s=t*2, pre_cpu=1, pre_s=4)
        old, new = [1, 8, 9], [2, 1, 3]
        ratios = study.median_ratios((clock(x), clock(y)) for x, y in zip(old, new))
        self.assertEqual(ratios["fit_speed_cpu"], 3)
        self.assertEqual(ratios["speed_cpu"], 2.5)
        self.assertEqual(ratios["speed_wall"], 2.2)
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                study.fit_ratios(clock(value), clock(1))


if __name__ == "__main__":
    unittest.main()
