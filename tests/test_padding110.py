import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Padding110(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads((ROOT / "results" / "padding110.json").read_text(encoding="utf8"))

    def test_fixed_groups_and_proof(self):
        d = self.d
        self.assertEqual((d["seed"], d["draws"]), (110031, 8000))
        self.assertEqual(d["modes"], ["q_full", "q_48", "f_full", "f_48"])
        self.assertEqual(set(d["groups"]), {"en", "zh"})
        for k, accounts, units in (("en", 1024, 14770), ("zh", 153, 9782)):
            z = d["groups"][k]
            self.assertEqual((z["segments"], z["accounts"], z["units"]), (1024, accounts, units))
        enc, kv, pos, scores = d["verify_per_model"]
        self.assertGreater(enc, 4 * 1500 * 512)
        self.assertGreaterEqual(kv, 12 * enc)
        self.assertEqual(scores, 51865 * pos)
        self.assertEqual(pos, 2 * (17 + 20 + 11 + 11))

    def test_delta_sign_and_interval_order(self):
        for group in self.d["groups"].values():
            for g in [group] + list(group["by_duration"].values()):
                a, b, c, d = g["segment_ce"]
                expected = [b - a, d - c, a - c, b - d, (b - a) - (d - c)]
                self.assertEqual(len(g["delta"]), 5)
                for actual, reference in zip(g["delta"], expected):
                    self.assertAlmostEqual(actual, reference, places=10)
                self.assertEqual(len(g["signs"]), 2)
                self.assertTrue(all(sum(row) == g["segments"] for row in g["signs"]))
                self.assertTrue(all(0 <= v <= g["units"] for v in g["wrong"]))
            self.assertEqual(len(group["ci"]), 5)
            for lo, hi in group["ci"]:
                self.assertLessEqual(lo, hi)

    def test_duration_rollup(self):
        self.assertEqual(self.d["range_labels"], ["le3", "gt3_le6", "gt6"])
        for g in self.d["groups"].values():
            rows = g["by_duration"]
            self.assertLessEqual(set(rows), set(self.d["range_labels"]))
            for field in ["units", "segments"]:
                self.assertEqual(sum(h[field] for h in rows.values()), g[field])
            for i in range(4):
                self.assertEqual(sum(h["wrong"][i] for h in rows.values()), g["wrong"][i])
                for metric, denominator in [("segment_ce", "segments"), ("token_ce", "units")]:
                    mu = sum(h[metric][i] * h[denominator] for h in rows.values()) / g[denominator]
                    self.assertAlmostEqual(mu, g[metric][i], places=10)

    def test_only_predeclared_comparisons(self):
        en = self.d["groups"]["en"]
        primary = en["delta"][0] >= 0.008 and en["ci"][0][0] > 0
        self.assertEqual(primary, self.d["primary"])
        self.assertEqual(primary and en["delta"][4] > 0, self.d["eligible"])
