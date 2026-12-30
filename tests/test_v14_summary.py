"""Reject missing starts, altered timings and misaligned V14 ablations."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import v14_summary as study


class Audit(unittest.TestCase):
    def test_starts(self):
        group = [dict(repeat=i, initial=3, loss=1, predicted=0,
                      **dict.fromkeys(study.SCORES, .6)) for i in range(1, 11)]
        self.assertEqual(study.average(group)["acc"], .6)
        for change in (dict(repeat=2), dict(loss=2), dict(free_nmi="nan"), dict(purity=.1)):
            with self.assertRaises(ValueError):
                study.average([dict(group[0], **change)] + group[1:])
        with self.assertRaises(ValueError):
            study.average(group[:-1])

    def test_replay(self):
        p = {("O", b, 321, m): (.1, .2, .1)
             for b, names in study.MODELS.items() for m in names.split()}
        with patch.object(study, "SHAPES", ["O"]), patch.object(study, "SEEDS", (321,)):
            self.assertEqual(len(list(study.schedules(p))), 3)
            p["O", "sync", 321, "fixed_left"] = (.1, .1, .1)
            with self.assertRaises(ValueError):
                list(study.schedules(p))
            for m in study.base.FACTOR.split():
                p["O", "sync", 321, m] = (.2, .2, .1)
            with self.assertRaises(ValueError):
                list(study.schedules(p))

    def test_parallel(self):
        rows = []
        fits = {}
        for i in (321, 322):
            for v in ("v13", "parallel"):
                for m in ("unsup", "semi"):
                    p = 1 if (i == 321) == (v == "v13") else 2
                    r = dict(seed=i, dataset="Y", model=m, profile=v, position=p,
                             initial="3", loss="1", **dict.fromkeys(study.TIMES, 1))
                    rows.append(r)
                    name = "parallel" if m == "semi" and v == "parallel" else m
                    fits["Y", "control" if v == "v13" else "primary", i, name] = r
        with TemporaryDirectory() as out, patch.object(study, "SHAPES", ["Y"]), \
                patch.object(study, "SEEDS", (321, 322)):
            def run(values):
                study.write(Path(out)/"Y.csv", values)
                return study.parallel_clocks(Path(out), fits)
            self.assertTrue(all(r["speed_cpu"] == 1 for r in run(rows)))
            for change in (dict(pre_cpu=2), dict(fit_cpu="inf"), dict(position=2), dict(loss="2")):
                with self.assertRaises(ValueError):
                    run([dict(rows[0], **change)]+rows[1:])
            with self.assertRaises(ValueError):
                run(rows+rows[:1])

    def test_yale(self):
        rows = [dict(seed=i, profile=p, seen=11, q=17, initial=5, loss=2, predicted=0,
                     repeat=j, **dict.fromkeys(study.SCORES, .5))
                for i in range(341, 381) for p in ("v13", "matched", "parallel", "joint")
                for j in range(1, 11)]
        with TemporaryDirectory() as out:
            def run(values):
                study.write(Path(out)/"Y.csv", values)
                return list(study.yale(Path(out)))
            self.assertEqual(len(run(rows)), 160)
            for change in (dict(seen=12), dict(initial=7), dict(seed=381)):
                with self.assertRaises(ValueError):
                    run(rows[:-10]+[dict(x, **change) for x in rows[-10:]])


if __name__ == "__main__":
    unittest.main()
