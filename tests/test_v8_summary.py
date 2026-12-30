"""Run with python3 experiments/test_v8_summary.py."""
import unittest
from v8_summary import FACTOR, SCORES, factorial, validate
from unittest.mock import patch


class Checks(unittest.TestCase):
    def test_pairing_and_sign(self):
        fits = {}
        for block in ("factor", "paired", "coupled"):
            for idx, name in enumerate(FACTOR.split()):
                r = {k: (.75, .65, .55, .50)[idx] for k in SCORES}
                r.update(initial=100, loss=(25, 35, 45, 50)[idx], head_acc=r["acc"])
                fits["Y", block, 1, name] = r
        with patch("v8_summary.SHAPES", {"Y": ()}), patch("v8_summary.BLOCKS",
                {b: ((1,), FACTOR) for b in ("factor", "paired", "coupled")}):
            for x in factorial(fits):
                self.assertAlmostEqual(x["add_left"], .10)
                self.assertAlmostEqual(x["add_right"], .20)
                self.assertAlmostEqual(x["both_minus_neither"], .25)
                self.assertAlmostEqual(x["interaction"], .05)
                self.assertEqual(x["beats_both_singles"], 1)
            fits["Y", "factor", 1, "fixed_left"]["initial"] = 99
            with self.assertRaises(ValueError):
                factorial(fits)

    def test_invalid_repeat(self):
        key = ("Y", "joint", 161, "semi")
        for starts in (range(1, 10), [1]*10):
            with self.assertRaises(ValueError):
                validate(key, [dict(repeat=i) for i in starts])


if __name__ == "__main__":
    unittest.main()
