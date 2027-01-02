"""Sanity checks for the 114A fixed-model forward comparisons."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((ROOT / "precision114.json").read_text(encoding="utf-8"))
STATIC = json.loads((ROOT / "static113.json").read_text(encoding="utf-8"))


class NumericalPrecision(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual((DATA["batch"], DATA["draws"]), (12, 8000))
        for lang, group in DATA["groups"].items():
            static = STATIC["groups"][lang]
            self.assertEqual(group["accounts"], static["accounts"])
            self.assertEqual(group["tokens"], static["tokens"])
            self.assertEqual(group["exact_export_replay_batches"], 86)
            self.assertEqual(group["segments"], 1024)
            paths = group["paths"]
            self.assertEqual([r["mode"] for r in paths],
                             ["export", "bf16", "encoder_attention_fp32", "fp32"])
            self.assertEqual(paths[0]["wrong"], static["wrong"][0])
            self.assertAlmostEqual(paths[0]["segment_ce"], static["segment_ce"][0], places=10)
            self.assertEqual(paths[0]["changed_top"], 0)
            self.assertEqual(paths[0]["kl"]["mean"], 0)
            self.assertEqual(paths[0]["active"][0] + paths[0]["pad"][0], 0)
            for p in paths:
                self.assertEqual(len(p["block_counts"]), 12)
                self.assertEqual([sum(row) for row in zip(*p["block_counts"])], p["active"] + p["pad"])
                for k in ("active", "pad"):
                    self.assertEqual(p[k][1], paths[0][k][1])
                    self.assertTrue(0 <= p[k][0] <= p[k][1])
                self.assertLessEqual(abs(paths[0]["wrong"] - p["wrong"]), p["changed_top"])
                self.assertLessEqual(p["changed_top"], group["tokens"])
                self.assertAlmostEqual(p["segment_ce"] - paths[0]["segment_ce"],
                                       p["ce_delta"]["mean"], places=10)
                for k in ("kl", "ce_delta"):
                    self.assertGreaterEqual(p[k]["std"], 0)
                    self.assertEqual(sorted(p[k]["quantiles"]), p[k]["quantiles"])
                for b in p["block_counts"][:6]:
                    self.assertEqual(b[1] + b[3], 1024 * 1500 * 9 * 512)

    def test_stopping_rule(self):
        checks = {}
        for lang, group in DATA["groups"].items():
            a, b = group["paths"][1], group["paths"][3]
            self.assertAlmostEqual(group["primary"]["mean"], b["segment_ce"] - a["segment_ce"])
            lo, hi = group["primary_ci"]
            self.assertLessEqual(lo, group["primary"]["mean"])
            self.assertLessEqual(group["primary"]["mean"], hi)
            checks[lang] = [a["active"][0] / a["active"][1] >= 0.05,
                            b["active"][0] * 2 <= a["active"][0],
                            b["kl"]["mean"] * 2 <= a["kl"]["mean"], hi <= 0.005]
        self.assertEqual(DATA["passed"], all(all(row) for row in checks.values()))
        self.assertEqual(checks, {"en": [True, True, True, False], "zh": [True, True, False, True]})
