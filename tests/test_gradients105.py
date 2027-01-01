"""Check public identities. These tests need no speech, private code, or lab login."""
from pathlib import Path
import json
import math
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


class GradientAudit(unittest.TestCase):
    def test_opportunity_decomposition(self):
        d = read("opportunity104")
        self.assertEqual(d["models"], ["othercv143", "softbase", "clean75"])
        self.assertEqual(sum(r["n"] for k, r in d["groups"].items() if k != "iv_separate"), 9796)
        self.assertLess(d["groups"]["iv_separate"]["n"], d["groups"]["iv_unseen"]["n"])
        for row in d["groups"].values():
            n, base, parent, teacher, tpos, ppos, tbest, pbest = row["totals"]
            self.assertTrue(0 < row["groups"] <= row["n"] <= n == row["tokens"])
            wanted = dict(base=base, parent=parent, teacher=teacher,
                          teacher_pos=tpos, parent_pos=ppos, pos_gap=tpos - ppos,
                          teacher_gain=base - teacher, parent_gain=base - parent,
                          gain_gap=parent - teacher, teacher_neg=tpos - base + teacher,
                          parent_neg=ppos - base + parent, abs_gap=2*(tpos - ppos) - parent + teacher,
                          teacher_better=tbest, parent_better=pbest)
            self.assertEqual(set(wanted), set(row["stats"]))
            for key, val in wanted.items():
                mean, low, high = row["stats"][key]
                self.assertAlmostEqual(mean, val / n, places=8)
                self.assertTrue(math.isfinite(low) and math.isfinite(high) and low <= high)

    def test_teacher_is_only_a_screen(self):
        doc = read("opportunity104")
        for name, row in [("iv", "iv_unseen"), ("cv", "cv_new")]:
            stats = doc["groups"][row]["stats"]
            passed = stats["teacher_gain"][1] > 0 and stats["pos_gap"][1] > 0
            if name == "iv":
                passed &= doc["groups"]["iv_separate"]["stats"]["pos_gap"][0] > 0
            self.assertEqual(doc["can_screen"][name], passed)
        self.assertLess(doc["groups"]["reading"]["stats"]["teacher_gain"][2], 0)

    def test_gradient_controls(self):
        doc = read("angles104")
        self.assertEqual((doc["seed"], doc["draws"]), (104073, 8000))
        for name, (n, bs) in {"iv": (48, 2), "en": (96, 4)}.items():
            row = doc["groups"][name]
            self.assertEqual((row["batches"], row["bs"]), (n, bs))
            total, selected, right = row["tokens"]
            self.assertTrue(0 < selected <= total and right > 0)
            for name in ("main", "cross"):
                r = row[name]
                for k in ["ce", "allkd", "allce"]:
                    self.assertAlmostEqual(r["kd"][0] - r[k][0], r["vs_" + k][0])
                for key, triple in r.items():
                    limit = 2 if key.startswith("vs_") else 1
                    self.assertTrue(all(abs(v) <= limit for v in triple))
                    self.assertLessEqual(triple[1], triple[2])
            m = row["main"]
            self.assertEqual(row["valid"], m["allce"][1] > 0)
            self.assertEqual(row["passed"], row["valid"] and all(
                m[k][1] > 0 for k in ("kd", "vs_ce", "vs_allkd")))
            self.assertFalse(row["valid"])

    def test_single_utterance_counts(self):
        doc = read("influence105")
        for block in doc["summary"]:
            stats = block["stats"].values()
            self.assertEqual(sum(t["n"] for t in stats), 12 * block["n"])
            self.assertEqual(sum(t["first"] for t in stats), block["n"])
            self.assertEqual(sum(t["dominant"] for t in stats), block["dominant"])
            self.assertLessEqual(block["dominant"], min(block["portion"], block["cos"]))
            self.assertEqual(block["stats"]["iv"]["n"], block["with_iv"])
            self.assertEqual(block["stats"]["iv"]["joined"], 0)
            self.assertLess(block["max_rel"], 0.00000220)
            self.assertEqual(block["clipped_lower_bound"], block["n"])
            self.assertEqual(block["enough"], block["dominant"] >= .1 * block["n"])
        self.assertEqual(doc["allowed"], all(t["enough"] for t in doc["summary"]))

    def test_bootstrap_is_paired_by_batch(self):
        import numpy as np
        d = read("influence105")
        a, b = d["summary"]
        stats = d["bootstrap"]
        self.assertEqual(a["n"], b["n"])
        n = a["n"]
        mixed = a["dominant"] + b["dominant"] - 2*stats["both"]
        self.assertEqual(n - mixed, stats["agree"])
        both = stats["both"]
        self.assertEqual(stats["mean"], (both + mixed / 2) / n)
        # The 128 aligned positions have only three possible paired averages.
        # Exact equal-tail quantiles of resampling this empirical histogram.
        pmf = np.array([n - mixed - both, mixed, both]) / n
        pdf = np.array([1.0])
        for _ in range(n):
            pdf = np.convolve(pdf, pmf)
        self.assertAlmostEqual(pdf.sum(), 1.0)
        exact = np.searchsorted(pdf.cumsum(), [.025, .975]) / (2*n)
        self.assertLessEqual(max(abs(exact - stats["ci"])), 1/n)

    def test_mask_summary(self):
        d = read("mechanism105")
        self.assertEqual(d["pct"], [0, 50, 90, 100])
        for name, row in d["groups"].items():
            self.assertEqual(sum(z["n"] for z in row["groups"].values()), row["n"])
            self.assertEqual(row["n_high"], row["groups"].get("high", {}).get("n", 0))
            self.assertLess(row["max_rel"], 1e-4)
            self.assertEqual(row["n_high_fp"], 0)
            for kind, z in row["groups"].items():
                self.assertEqual(len(z["layers"]), 12)
                self.assertEqual({v["name"] for v in z["layers"]},
                                 {b + str(i) for b in ("encoder", "decoder") for i in range(6)})
                for k in ("tw4", "cut", "fp", "summary"):
                    for values in z[k].values():
                        self.assertEqual(len(values), 4)
                        self.assertEqual(sorted(values), values)
                        self.assertTrue(all(math.isfinite(v) for v in values))
                if kind == "high":
                    self.assertGreater(z["tw4"]["norm"][0], row["threshold"])
                else:
                    self.assertLessEqual(z["tw4"]["norm"][-1], row["threshold"])
                self.assertTrue(0 <= z["neg_cos"] <= z["n"])
            for trial in row["trials"].values():
                self.assertEqual([v[0] for v in trial["moves"]], [.0005, .00005])
                for _, pred, actual, changed in trial["moves"]:
                    self.assertTrue(pred < 0 and trial["ce"] + actual >= 0)
                    self.assertTrue(0 < changed < 44040192)
        iv = d["groups"]["iv"]["groups"]
        self.assertLess(iv["high"]["summary"]["clip"][1], iv["regular"]["summary"]["clip"][1])
        self.assertLess(iv["high"]["summary"]["ratio"][1], .01)
        self.assertGreater(iv["regular"]["summary"]["ratio"][1], .5)


if __name__ == "__main__":
    unittest.main()
