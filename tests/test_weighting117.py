import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from weighting117 import apply, calibrate, decision_a, decision_b, effective


class Weighting(unittest.TestCase):
    def test_effective(self):
        self.assertEqual(effective([1.0] * 12), 12)
        self.assertAlmostEqual(effective([1, 2, 3]), 36 / 14)
        self.assertAlmostEqual(effective([1e125, 2e125, 3e125]), 36 / 14)
        for v in ([], [0], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                effective(v)

    def test_calibration_preserves_label_weight_only_in_sample(self):
        groups = ["iv", "iv", "tw", "tw", "tw"]
        energies = [1., 81., 1., 4., 9.]
        coeff = [3., 1., 1., 2., 4.]
        stats = calibrate(groups, energies, coeff)
        self.assertEqual(stats["iv"][0], 5.)
        weights = apply(groups, energies, stats)
        for group in set(groups):
            ids = [i for i, g in enumerate(groups) if group == g]
            self.assertAlmostEqual(sum(weights[i] * coeff[i] for i in ids),
                                   sum(coeff[i] for i in ids))
        single = calibrate(["iv"], [81.], [1.])
        self.assertEqual(apply(["iv"], [81.], single), [1.])
        self.assertLess(apply(["iv"], [81.], stats)[0], 1.)
        self.assertGreater(apply(["iv"], [1.], stats)[0], 1.)
        with self.assertRaises(ValueError):
            calibrate(["iv"], [1.], [1., 2.])
        with self.assertRaises(KeyError):
            apply(["unknown"], [1.], stats)

    def test_a(self):
        row = json.loads((ROOT / "results" / "weighting117a.json").read_text(encoding="utf8"))
        p = row["paired"]
        self.assertEqual(row["protocol"], 8299741765)
        self.assertEqual(row["groups"], 512)
        self.assertEqual(p["pairs"] + row["lost"], 256)
        self.assertEqual(row["dominance"], [28, 33])
        self.assertEqual(row["clipped"], [512, 512])
        self.assertAlmostEqual(p["mean"], p["modified"] - p["base"])
        self.assertLess(p["ci"][0], 0)
        self.assertGreater(p["ci"][1], 0)
        self.assertGreater(row["neff"][1], row["neff"][0])
        self.assertLess(row["neff"][1] / row["neff"][0], 1.15)
        self.assertFalse(row["passed"])
        self.assertEqual(row["passed"], decision_a(row))

    def test_gate_edges(self):
        r = dict(neff=[1., 1.15], dominance=[4, 4], paired=dict(pairs=220, ci=[0.1, 0.2]))
        self.assertTrue(decision_a(r))
        r["paired"]["ci"][0] = 0
        self.assertFalse(decision_a(r))
        r.update(lo=[0.01] * 10, mean=[0.04] * 10, mass=dict(tw=1., iv=0.9, en=1.1, cv=1., lib=1.))
        self.assertTrue(all(decision_b(r).values()))
        r["mass"]["iv"] = 0.899
        r["lo"][-1] = 0
        r["lo"][1] = -0.1
        r["mean"][6] = -0.001
        self.assertEqual(decision_b(r), dict(control=False, gain=False, parts=False,
                                             effective=True, dominance=True, proportions=False))

    def test_b(self):
        row = json.loads((ROOT / "results" / "weighting117b.json").read_text(encoding="utf8"))
        ref = json.loads((ROOT / "results" / "halves117.json").read_text(encoding="utf8"))
        p = row["paired"]
        self.assertEqual(row["protocol"], 8300069451)
        self.assertEqual(ref["protocol"], 8300407507)
        self.assertEqual(sum(row["train_counts"].values()), row["groups"] * 12)
        self.assertEqual(sum(row["cal_counts"].values()), 128 * 12)
        self.assertEqual(row["cal_counts"]["iv"], 92)
        self.assertEqual(row["overlap"], 73)
        self.assertTrue(row["first128"] and row["unit_same"])
        self.assertEqual(p["dominance"], [36, 19])
        for i in range(3):
            self.assertAlmostEqual(p["mean"][i+6], p["mean"][i+3] - p["mean"][i])
        self.assertAlmostEqual(p["mean"][-1], sum(p["mean"][6:9] + [p["mean"][8]]) / 4)
        for lo, mean, hi in zip(p["lo"], p["mean"], p["hi"]):
            self.assertLess(lo, mean)
            self.assertLess(mean, hi)
        self.assertLess(p["lo"][2], 0)
        self.assertLess(p["hi"][-1], 0)
        self.assertEqual(p["checks"], decision_b(p))
        self.assertEqual(row["passed"], all(p["checks"].values()))
        self.assertFalse(p["passed"] or row["passed"])
        self.assertTrue(ref["details"]["proof"])
        self.assertEqual(row["reference"]["counts"], ref["details"]["counts"])
        self.assertEqual(sum(row["reference"]["counts"].values()), 1344)
        for k, size in (("tw", 384), ("iv", 384), ("en", 576)):
            block = ref["paired"][k]
            self.assertEqual(block["n"], size)
            self.assertTrue(1 / block["top"] <= block["neff"] <= min(size, 1 / block["top"]**2))
            self.assertLess(block["err"], 1e-6)
            self.assertEqual(block["cos"] > 0.5, k == "iv")
