"""Run with python3 experiments/test_v11_summary.py."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_v10_summary import records
import v11_summary as study


def synthetic(d, b, i, m):
    rows = records(d, b, i, m)
    if b == "short":
        for r in rows:
            r.update(steps=2, step_sum=.075, loss=80, reconstruction=80)
    if b == "control" and d in ("O", "C") and m != "unsup":
        for r in rows:
            r["alpha"] = 100
    return rows


def history(d, b, i, m):
    end = synthetic(d, b, i, m)[0]["loss"]
    if m in study.FROZEN:
        return []
    return [dict(dataset=d, block=b, seed=i, model=m, iteration=j, step=step,
                 before=a, prior_rec=a, encoder=a, rec_gain=0, after=c, reconstruction=c)
            for j, (step, a, c) in enumerate(((.05, 100, 90), (.025, 90, 80), (.025, 80, end)), 1) if b != "short" or j <= 2]


class Tests(unittest.TestCase):
    def test_full_replay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            trace = folder/"traces"
            trace.mkdir()
            for d in study.SHAPES:
                for b, (seeds, models) in study.BLOCKS.items():
                    for i in seeds:
                        name = f"{d}_{b}_{i}.csv"
                        study.write(folder/name, [r for m in models.split()
                                                  for r in synthetic(d, b, i, m)])
                        if b != "control":
                            study.write(trace/name, [r for m in models.split()
                                                     for r in history(d, b, i, m)])
            fits = study.load(folder)
            self.assertEqual(len(fits), 840)
            self.assertEqual(len(study.table2(fits)), 150)
            self.assertEqual(len(study.factorial(fits)), 960)
            self.assertEqual(len(study.trace_rows(trace, fits)), 30)
            path = trace/"Y_sync_221.csv"
            rows = study.read(path)
            # Preserve total movement while breaking equality of two individual steps.
            rows[0]["step"], rows[1]["step"] = rows[1]["step"], rows[0]["step"]
            study.write(path, rows)
            with self.assertRaisesRegex(ValueError, "Unequal synchronized"):
                study.trace_rows(trace, fits)
            path = folder/"C_control_221.csv"
            rows = study.read(path)
            for r in rows:
                if r["model"] == "semi":
                    r["alpha"] = 10
            study.write(path, rows)
            with self.assertRaisesRegex(ValueError, "configuration"):
                study.load(folder)

    def test_reject_corruption(self):
        key = ("C", "sync", 221, "semi")
        fit = study.validate(key, synthetic(*key))
        for field, bad in (("iteration", 2), ("encoder", 101), ("step", float("nan")),
                           ("prior_rec", 200), ("rec_gain", float("inf")), ("after", 88)):
            rows = history(*key)
            rows[0][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                study.trajectory(rows, fit, key)


if __name__ == "__main__":
    unittest.main()
