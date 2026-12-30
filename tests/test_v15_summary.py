"""Check missing comparisons, pairing, schedule parity and timing controls."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import v15_summary as study


class Audit(unittest.TestCase):
    def test_matched_steps(self):
        p = {("O", b, 501, m): (.2, .2, .1)
             for b, names in study.MODELS.items() for m in names.split()}
        with patch.object(study, "SHAPES", ("O",)), patch.object(study, "SEEDS", (501,)):
            self.assertEqual(len(list(study.schedules(p))), 2)
            p["O", "sync", 501, "fixed_right"] = (.2, .1, .1)
            with self.assertRaises(ValueError):
                list(study.schedules(p))

    def test_start(self):
        x = dict(decay=.3, rank=93, damping=3, pre_steps=12, initial=20,
                 majority=.05, coverage=1, alpha=100)
        study.same_start([x, dict(x, loss=9)], "O")
        for k in x:
            with self.assertRaises(ValueError):
                study.same_start([x, dict(x, **{k: 0})], "O")

    def test_cross(self):
        records = [dict(seed=501, profile=p, model=m, initial=2, loss=1, step1=.2,
                        step2=.2, step3=.2, repeat=t, **dict.fromkeys(study.SCORES, .6))
                   for p in ("v14", "v15") for m in study.base.FACTOR.split() for t in range(1, 11)]
        fits = {("O", "ref", 501, "semi"): {"initial": 2}}
        with TemporaryDirectory() as out, patch.object(study, "SEEDS", (501,)):
            def run(rows):
                study.write(Path(out)/"O_501.csv", rows)
                return list(study.cross_rows(Path(out), fits))
            data = run(records)
            self.assertEqual(len(data), 8)
            self.assertTrue(all(r["wins"] == 0 for r in study.cross_effects(data)))
            for change in (dict(step3=.1), dict(seed=502), dict(initial=1), dict(profile="v15"),
                           dict(loss=3), dict(repeat=2), dict(free_acc="nan")):
                with self.assertRaises(ValueError):
                    run([dict(records[0], **change)]+records[1:])
            with self.assertRaises(ValueError):
                run(records[:-10])

    def test_clocks(self):
        rows = [dict(dataset="Y", seed=i, profile=p, position=k if i == 541 else 4-k, masks=3,
                     pre_cpu=1, pre_wall=1, fit_cpu=2, fit_wall=2, initial=5, loss=3,
                     matched=int(k > 1)) for i in (541, 542)
                for k, p in enumerate(("v14", "v15", "batch"), 1)]
        with TemporaryDirectory() as out, patch.object(study, "SHAPES", ("Y",)):
            def run(records):
                study.write(Path(out)/"Y.csv", records)
                return list(study.timing(Path(out)))
            self.assertTrue(all(r["batch_over_cached_cpu"] == 1 for r in run(rows)))
            for change in (dict(pre_cpu=2), dict(fit_wall="inf"), dict(matched=0),
                           dict(loss=2), dict(position=3), dict(masks=1)):
                with self.assertRaises(ValueError):
                    run(rows[:-1]+[dict(rows[-1], **change)])
            with self.assertRaises(ValueError):
                run(rows[:-1])


if __name__ == "__main__":
    unittest.main()
