import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import v17_summary as study


class Probe(unittest.TestCase):
    def test_pairing(self):
        with TemporaryDirectory() as tmp, patch.object(study, "SHAPES", ("Y",)):
            folder = Path(tmp)
            for seed in (731, 732):
                rows = [dict(dataset="Y", seed=seed, profile=v, step=.01,
                             F=j/10, L=0, S=0, R=1, H=1, masks_equal=3,
                             separate_cpu=6, separate_wall=8, batch_cpu=4, batch_wall=4)
                        for j, v in enumerate(study.PROFILES)]
                study.write(folder/f"Y_{seed}.csv", rows)
            a, b = list(study.probes(folder))
            self.assertEqual((a["v17_F"], b["speed_cpu"], b["speed_wall"]), (.1, 1.5, 2.))
            for change in (dict(step=.02), dict(seed=700), dict(F=.001),
                           dict(R="NaN"), dict(batch_cpu=0), dict(masks_equal=2)):
                study.write(folder/"Y_732.csv", [dict(rows[0], **change), rows[1]])
                with self.assertRaises(ValueError):
                    list(study.probes(folder))

    def test_identical_centers_and_loss(self):
        with TemporaryDirectory() as tmp, patch.object(study, "SHAPES", {"Y": (8, 10, 2)}), \
                patch.object(study, "SEEDS", (701,)), patch.object(study, "factorial", return_value=[]), \
                patch.object(study, "effects", return_value=[]):
            folder = Path(tmp)
            rows = [dict(dataset="Y", seed=701, model=m, repeat=j, centers=f"{j} {j%10+1}",
                         loss=7, **dict.fromkeys(study.SCORES, .5))
                    for m in study.FACTOR.split() for j in range(1, 11)]
            fits = {("Y", "sync17", 701, m): dict(loss="7") for m in study.FACTOR.split()}
            path = folder/"Y_sync17_701.csv"
            study.write(path, rows)
            self.assertEqual(len(study.matched_centers(folder, fits)["center_scores"]), 4)
            for change in (dict(centers="2 1"), dict(centers="1 1"), dict(centers="1 11"),
                           dict(loss=3), dict(model="unknown"), dict(acc=2)):
                study.write(path, [dict(rows[0], **change)]+rows[1:])
                with self.assertRaises(ValueError):
                    study.matched_centers(folder, fits)

    def test_new_pair_definitions(self):
        fits = {("Y", b, i, m): dict.fromkeys(study.SCORES, x)
                for b, x in (("full16", .5), ("full17", .75), ("sync16", .6), ("sync17", .7))
                for i in (1, 2) for m in ("semi", "unsup")}
        with patch("v16_summary.SHAPES", ("Y",)):
            kw = dict(profiles=study.PROFILES, seeds=(1, 2))
            rows = list(study.contrasts(fits, **kw))
            acc = {r["control"]: r["delta"] for r in rows if r["metric"] == "acc"}
            self.assertEqual(acc["v16"], .25)
            self.assertEqual(acc["unsup"], 0)
            self.assertAlmostEqual(acc["sync16"], .1)
            for row in study.intervals(fits, 80, **kw):
                self.assertEqual((row["low"], row["high"]), (.25, .25))


if __name__ == "__main__":
    unittest.main()
