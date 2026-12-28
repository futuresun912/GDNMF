"""Run with python3 experiments/test_v12_diagnostics.py."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v6_summary import SCORES, SHAPES, read, write
from v12_diagnostics import DEPTH_DATA, DEPTHS, SIZES, depth_rows, scaling_rows

SEEDS = (241, 242)


def fit():
    return dict(initial=100, loss=80, **dict.fromkeys(SCORES, .7))


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.fits = {(d, "joint", i, "semi"): fit() for d in SHAPES for i in SEEDS}

    def test_confirmation(self):
        from v12_diagnostics import confirmation_rows
        for d, (_, n, _) in SHAPES.items():
            rows = [dict(dataset=d, seed=i, q=math.ceil(n/10), repeat=j, model=m, **fit())
                    for i in (261, 262, 263) for m in ("v11", "joint", "code") for j in range(1,11)]
            path = self.path/(d + ".csv")
            write(path, rows)
        self.assertEqual(len(confirmation_rows(self.path)), 45)
        rows[-1]["initial"] = 101
        write(path, rows)
        with self.assertRaisesRegex(ValueError, "Metadata"):
            confirmation_rows(self.path)
        write(path, rows[:-10])
        with self.assertRaisesRegex(ValueError, "groups"):
            confirmation_rows(self.path)

    def test_depth(self):
        for d in DEPTH_DATA:
            p, n, k = SHAPES[d]
            q = math.ceil(n/10)
            mask = "-".join(str(j) for j in range(1, q+1))
            for i in SEEDS:
                rows = []
                rank = min(p, n)
                for depth in DEPTHS:
                    rank = math.ceil(.3*rank)
                    for j in range(1, 11):
                        row = dict(dataset=d, seed=i, classes=k, n=n, q=q, mask=mask,
                                   depth=depth, rank=rank, alpha=100, decay=.3, repeat=j, **fit())
                        if depth == 1:
                            row["nmi"] = .5 if i == 241 else .8
                        rows.append(row)
                write(self.path / f"{d}_{i}.csv", rows)
        out = depth_rows(self.path, self.fits, SEEDS)
        self.assertEqual(len(out), 15)
        self.assertAlmostEqual(out[0]["two_nmi_delta"], .05)
        self.assertEqual(out[0]["two_nmi_wins"], 1)
        self.assertEqual(out[0]["nmi_wins_vs_two"], 1)
        self.assertEqual(out[2]["two_nmi_wins"] + out[2]["nmi_wins_vs_two"], 0)
        path = self.path / "O_241.csv"
        rows = read(path)
        changed = [dict(r, mask="-".join(r["mask"].split("-")[::-1]))
                   if r["depth"] == "1" else r for r in rows]
        write(path, changed)
        with self.assertRaisesRegex(ValueError, "mask"):
            depth_rows(self.path, self.fits, SEEDS)
        rows[10]["nmi"] = .3
        write(path, rows)
        with self.assertRaisesRegex(ValueError, "replay"):
            depth_rows(self.path, self.fits, SEEDS)

    def scaling_inputs(self):
        timings = [(1, 1), (4, 1), (4, 4), (8, 4), (8, 4)]
        write(self.path / "kernel.csv",
              [dict(samples=n, observed=math.ceil(n/10), classes=20, groups=80,
                    repeat=j, exact_cpu=x, grouped_cpu=y, relative_error=.25)
               for n in SIZES for j, (x, y) in enumerate(timings, 1)])
        rows = []
        for d, (_, n, k) in SHAPES.items():
            q = math.ceil(n/10)
            for i in SEEDS:
                for j in range(1, 11):
                    row = dict(dataset=d, seed=i, observed=q, groups=min(q, 4*k),
                               repeat=j, **fit())
                    if d == "O":
                        row["acc"] = .6
                    rows.append(row)
        write(self.path / "bounded.csv", rows)

    def test_kernel(self):
        self.scaling_inputs()
        rows, _ = scaling_rows(self.path, self.fits, SEEDS)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["cpu_ratio"], 2)
        self.assertEqual(rows[0]["exact_cpu"] / rows[0]["grouped_cpu"], 1)
        self.assertEqual(rows[0]["relative_error"], .25)
        path = self.path / "kernel.csv"
        data = read(path)
        for field, value in (("grouped_cpu", 0), ("relative_error", math.inf), ("repeat", 2)):
            write(path, [dict(data[0], **{field: value})] + data[1:])
            with self.subTest(field=field), self.assertRaises(ValueError):
                scaling_rows(self.path, self.fits, SEEDS)

    def test_bounded(self):
        self.scaling_inputs()
        _, rows = scaling_rows(self.path, self.fits, SEEDS + (243,))
        self.assertEqual(len(rows), 5)
        self.assertAlmostEqual(next(r for r in rows if r["dataset"] == "O")["delta_acc"], -.1)
        path = self.path / "bounded.csv"
        data = read(path)
        for field, value in (("groups", 81), ("initial", 90), ("seed", 243), ("repeat", 2)):
            write(path, [dict(r, **{field: value}) if r["dataset"] == "O" else r for r in data])
            with self.subTest(field=field), self.assertRaises(ValueError):
                scaling_rows(self.path, self.fits, SEEDS)
        # No approximation is possible when every observation is its own group.
        write(path, [dict(r, nmi=.6) if r["dataset"] == "Y" else r for r in data])
        with self.assertRaisesRegex(ValueError, "replay"):
            scaling_rows(self.path, self.fits, SEEDS)


if __name__ == "__main__":
    unittest.main()
