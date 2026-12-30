"""Regression tests for the paired V13 audit."""
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import v13_summary as study


class Checks(unittest.TestCase):
    def test_schedule(self):
        p = {}
        for b, names in study.MODELS.items():
            for m in names.split():
                p['Y', b, 1, m] = (.1, .1, .1)
        with patch.object(study, "SHAPES", ("Y",)), patch.object(study, "SEEDS", (1,)):
            self.assertEqual(len(list(study.schedules(p))), 2)
            p['Y', 'sync', 1, 'fixed_right'] = (.1, .05, .1)
            with self.assertRaises(ValueError):
                list(study.schedules(p))
            for m in study.base.FACTOR.split():
                p['Y', 'sync', 1, m] = (.1, .2, .1)
            with self.assertRaises(ValueError):
                list(study.schedules(p))

    def test_clocks(self):
        data, fits = [], {}
        for i, order in zip(study.SEEDS, permutations((1, 2, 3))):
            for m in ('unsup', 'semi'):
                for v, k in zip(('v12', 'direct', 'v13'), order):
                    data.append(dict(dataset='Y', seed=i, model=m, profile=v, position=k,
                                     loss='2', initial='3', steps=3, pre_cpu=1,
                                     fit_cpu=3 if v == 'v12' else 1, fit_wall=2, pre_wall=1,
                                     relative_code_error=0, relative_loss_error=0))
                    fits['Y', 'control' if v == 'v12' else 'primary', i, m] = data[-1].copy()
        test = lambda rows: study.timed_dataset("Y", rows, fits)
        rows = test(data)
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r['v12_to_v13_cpu'] == 2 for r in rows))
        for change in (dict(loss='1'), dict(position=0), dict(steps=2),
                       dict(fit_cpu='nan'), dict(pre_cpu=0), dict(relative_code_error=1)):
            with self.assertRaises(ValueError):
                test([dict(data[0], **change)] + data[1:])
        with self.assertRaises(ValueError):
            test(data + data[:1])
        with self.assertRaises(ValueError):
            test(data[:-1])

    def test_restarts(self):
        data = []
        for seed in range(301, 313):
            for kind in ('single', 'triple'):
                for j in range(1, 11):
                    n = 161000+seed
                    data.append(dict(seed=seed, model=kind, repeat=j, q=17, classes_seen=11,
                                     selected=1 if kind == 'single' else 2, start1=n,
                                     start2=n+1000003, start3=n+2000006, cpu=1, wall=1,
                                     loss1=12, loss2=10, loss3=11, loss=12 if kind == 'single' else 10,
                                     **{k: .6 for k in study.SCORES}))
        with TemporaryDirectory() as out, patch.object(study, "SEEDS", ()):
            def check():
                study.write(Path(out)/"Y.csv", data)
                return list(study.restart_rows(Path(out), {}))
            self.assertEqual(len(check()), 12)
            for row in data[-10:]:
                row["selected"] = 3
                row["loss"] = 11
            with self.assertRaises(ValueError):
                check()

    def test_strongest_control(self):
        with patch.object(study, 'SHAPES', ('Y',)), patch.object(study, 'QUARTETS', ('sync',)), \
                patch.object(study, 'SCORES', ()):
            rows = []
            for k in ('head_acc', 'loss_reduction'):
                for x, y in ((.8, .4), (.4, .8)):
                    rows.append(dict(metric=k, dataset="Y", block="sync", full=.7,
                                     left_only=x, right_only=y, neither=.5, add_left=.7-y,
                                     add_right=.7-x, both_minus_neither=.2,
                                     interaction=0, beats_both_singles=0))
            for r in study.effects(rows):
                self.assertAlmostEqual(r["margin"], -.1)
                self.assertGreater(r["add_left"], 0)
                self.assertEqual(r["wins"], 0)


if __name__ == '__main__':
    unittest.main()
