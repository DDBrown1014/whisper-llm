"""Check equal-weight merging, matched distance and decision from public numbers."""
import json
import math
import unittest
from pathlib import Path


DATA = json.loads((Path(__file__).resolve().parents[1] / "results/average112.json")
                  .read_text(encoding="utf8"))


class Midpoint112(unittest.TestCase):
    def test_distance_and_codes(self):
        d_a, d_b, d_m, d_short = DATA["distances"]
        self.assertAlmostEqual(d_a * DATA["factor"], d_m, places=12)
        self.assertLess(abs(d_short - d_m), 2e-6 * d_m)
        self.assertGreaterEqual(d_m, abs(d_a - d_b) / 2 - 1e-5)
        self.assertLessEqual(d_m, (d_a + d_b) / 2 + 1e-5)
        n, dif, moved, third, from_a, from_b, nonzero, ties_a, ties_b = DATA["midpoint"]
        self.assertEqual(n, 44040192)
        self.assertEqual(from_a + from_b, dif + 2 * moved + third)
        self.assertTrue(0 <= third <= dif and 0 <= moved <= n - dif)
        self.assertTrue(0 < nonzero < n)
        self.assertEqual(ties_a + ties_b, 0)
        total, ties, a, b, mid, short, gap, between = DATA["ternary"]
        self.assertEqual(total, n)
        self.assertEqual(ties, 0)
        self.assertEqual(between, dif)
        for left, right, rel in [(a, mid, from_a), (b, mid, from_b),
                                 (a, b, dif), (mid, short, gap)]:
            self.assertTrue(abs(left - right) <= rel <= left + right)

    def test_pairs(self):
        self.assertEqual(DATA["modes"], ["143", "refa101", "refb101", "mid112",
                                         "shrink112", "logit_mean"])
        self.assertEqual(DATA["draws"], 8000)
        self.assertEqual(DATA["seeds"], [112031, 112032])
        self.assertEqual(set(DATA["groups"]), {"en", "zh"})
        self.assertEqual(DATA["contrasts"], [
            "mid-parents", "mid-143", "mid-short", "mid-A", "mid-B", "A-143",
            "B-143", "logits-parents", "logits-143", "mid-logits",
        ])
        for lang, b in DATA["groups"].items():
            self.assertEqual(b["segments"], 1024)
            self.assertEqual(b["accounts"], {"en": 1024, "zh": 153}[lang])
            self.assertEqual(b["units"], {"en": 14770, "zh": 9782}[lang])
            self.assertEqual(b["wrong"][0], {"en": 2150, "zh": 176}[lang])
            self.assertEqual(len(b["wrong"]), 6)
            self.assertTrue(all(0 <= n <= b["units"] for n in b["wrong"]))
            x, a, c, m, s, l = b["segment_ce"]
            mean = (a + c) / 2
            self.assertLessEqual(l, mean + 1e-10)
            values = [m - mean, m - x, m - s, m - a, m - c, a - x, c - x,
                      l - mean, l - x, m - l]
            for j, v in enumerate(values):
                self.assertAlmostEqual(b["delta"][j], v, places=11)
                lo, hi = b["ci"][j]
                self.assertTrue(math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
                self.assertEqual(sum(b["signs"][j]), b["segments"])
            self.assertEqual(b["signs"][7][-1], 0)

    def test_gate(self):
        eligible = True
        for lang, b in DATA["groups"].items():
            d = b["delta"]
            g = dict(ce_vs_parent=d[0] < 0, ce_vs_143=d[1] <= 0,
                     errors_vs_143=b["wrong"][3] <= b["wrong"][0], ce_vs_short=d[2] < 0)
            if lang == "en":
                g.update(upper_vs_parent=b["ci"][0][1] < 0, upper_vs_short=b["ci"][2][1] < 0)
            self.assertEqual(g, b["gates"])
            eligible &= all(g.values())
        self.assertEqual(eligible, DATA["eligible"])
