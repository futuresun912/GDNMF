import unittest

from v17_attribution import FACTOR, attribution


class Attribution(unittest.TestCase):
    def setUp(self):
        self.fits, self.paths = {}, {}
        for d, shift in (("Y", 0), ("C", .25)):
            for i in (1, 2):
                for m in FACTOR.split():
                    key = d, "sync17", i, m
                    r = dict(initial="8", loss="2", acc=.5, nmi=.5, purity=.75,
                             steps="2", step_sum=".3")
                    if m == "fixed_left":
                        # Positive between-group association, negative within each.
                        r.update(loss=str(2+8*shift+i), acc=.5-shift+(i-1)*.125)
                    self.fits[key] = r
                    self.paths[key] = (.1, .2)

    def test_conditional_counts_and_within_dataset_correlation(self):
        rows = attribution(self.fits, [1, 2], paths=self.paths)
        self.assertEqual(len(rows), 6)
        a, b = (r for r in rows if r["dataset"] == "all")
        self.assertEqual(a["control"], "fixed_left")
        self.assertEqual(a["trials"], 4)
        self.assertEqual(a["loss_reduction"], .3125)
        self.assertEqual(a["acc"], .0625)
        self.assertEqual(a["loss_acc_corr"], -1)
        self.assertEqual(a["loss_wins"], 4)
        self.assertEqual(a["loss_and_acc_wins"], 2)
        self.assertEqual(a["loss_win_acc_worse"], 1)
        self.assertEqual(a["acc_ties"], 1)
        self.assertEqual(a["nmi_ties"], 4)
        self.assertEqual(b["loss_acc_corr"], "")
        self.assertEqual(b["loss_ties"], 4)

    def test_equal_totals_do_not_imply_equal_paths(self):
        self.paths["C", "sync17", 2, "fixed_both"] = (.2, .1)
        with self.assertRaises(ValueError):
            attribution(self.fits, [1, 2], paths=self.paths)

    def test_invalid_pairs(self):
        with self.assertRaises(ValueError):
            attribution(self.fits, [1, 1])
        self.fits["Y", "sync17", 1, "fixed_right"]["initial"] = "9"
        with self.assertRaises(ValueError):
            attribution(self.fits, [1, 2])
        del self.fits["Y", "sync17", 1, "fixed_right"]
        with self.assertRaises(ValueError):
            attribution(self.fits, [1, 2])


if __name__ == "__main__":
    unittest.main()
