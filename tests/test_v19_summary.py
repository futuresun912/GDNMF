"""Small, synthetic split logs exercise the complete V19 summary path."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import v19_summary as study


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def example(root):
    (root/"trials"/"traces").mkdir(parents=True)
    (root/"centers").mkdir()
    for i in study.MAIN:
        for block, models in study.MODELS.items():
            filename = f"Y_{block}_{i}.csv"
            fits, trace, shared = [], [], []
            for m in models:
                base = dict(dataset="Y", seed=i, model=m)
                supervised = m != "unsup"
                head = .5 if supervised else "NaN"
                stats = dict(base, block=block, n=20, classes=2, rank=3, damping=1, decay=.7,
                             q=2 if supervised else 0, alpha=10 if supervised else 0,
                             pre_steps=5, steps=3, stop="budget", step_sum=.3, drift=.1,
                             initial=8, loss=5, reconstruction=5, supervision=0, head_acc=head,
                             majority=head, coverage=head, head_macro=head, setup_s=0,
                             reset_left="NaN", reset_right="NaN", reset_both="NaN",
                             chain_gain=0, chain_step_sum=0, pre_cpu=1,
                             fit_cpu=2 if block == "ref" else 1, fit_s=1, pre_s=1, eval_s=1)
                score = .625
                if m in ("fixed_left", "fixed_right"):
                    score = .875 if (i == 901) == (m == "fixed_left") else .25
                for j in range(1, 11):
                    metrics = dict.fromkeys(study.SCORES, score)
                    fits.append(dict(stats, repeat=j, **metrics))
                    if block == "sync":
                        shared.append(dict(base, repeat=j, centers=f"{j} {j+1}", loss=5, **metrics))
                for j in range(1, 4):
                    trace.append(dict(base, block=block, iteration=j, step=.1, before=9-j,
                                      encoder=9-j, after=8-j, prior_rec=9-j, reconstruction=8-j, rec_gain=0))
            save(root/"trials"/filename, fits)
            save(root/"trials"/"traces"/filename, trace[::-1])
            if shared:
                save(root/"centers"/filename, shared)


class Audit(unittest.TestCase):
    def setUp(self):
        patches = patch.multiple(study, SHAPES={"Y": (20, 2)}, MAIN=(901, 902), CHECK=(901, 902))
        patches.start()
        self.addCleanup(patches.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        example(self.root)

    def test_summary(self):
        tables = study.comparisons(*study.audit(self.root), repeats=100)
        self.assertEqual(len(tables["fits"]), 22)
        self.assertEqual(len(tables["centers"]), 8)
        self.assertEqual(len(tables["table2"]), 6)
        self.assertEqual(sum(r["plotted"] for r in tables["figure2"]), 2)
        ref = next(r for r in tables["speed"] if r["control"] == "ref")
        self.assertEqual((ref["speed_cpu"], ref["fit_speed_cpu"]), (1.5, 2.0))
        # max of per-split controls, not max of the two averages
        for r in tables["freeze"]:
            if r["metric"] == "acc" and r["control"] == "stronger":
                self.assertEqual((r["low"], r["high"], r["trials"], r["wins"]), (-.25, -.25, 2, 0))

    def test_corruptions(self):
        for subdir, block, key, value in (
            ("trials", "final", "repeat", 2), ("trials", "ref", "fit_s", "NaN"),
            ("trials", "fast", "acc", -1), ("trials", "final", "free_acc", "inf"),
            ("trials", "sync", "initial", 9), ("trials", "ablate", "seed", 902),
            ("trials/traces", "sync", "encoder", 9), ("trials/traces", "final", "step", .2),
            ("trials/traces", "ref", "before", 6.0000000001),
            ("centers", "sync", "centers", "2 2"), ("centers", "sync", "centers", "2 1"),
            ("centers", "sync", "loss", 4), ("centers", "sync", "loss", "NaN")
        ):
            with self.subTest(key=key, value=value):
                path = self.root/subdir/f"Y_{block}_901.csv"
                valid = list(study.read(path))
                save(path, [dict(valid[0], **{key: value})]+valid[1:])
                with self.assertRaises(ValueError):
                    study.audit(self.root)
                save(path, valid)

    def test_equal_total_is_not_a_matched_path(self):
        path = self.root/"trials"/"traces"/"Y_sync_901.csv"
        rows = list(study.read(path))
        rows[0]["step"], rows[1]["step"] = .05, .15
        save(path, rows)
        with self.assertRaisesRegex(ValueError, "matched steps"):
            study.audit(self.root)

    def test_missing_file(self):
        (self.root/"centers"/"Y_sync_902.csv").unlink()
        with self.assertRaises(ValueError):
            study.audit(self.root)

    def test_stratified_resampling(self):
        paired = study.compare("all", "ref", "acc", [1, 1, 0, 0], [0, 0, 1, 1], 2, 100)
        self.assertEqual((paired["low"], paired["high"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
