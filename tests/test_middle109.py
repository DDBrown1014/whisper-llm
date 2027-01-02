"""Check the arithmetic of the frozen two-view diagnostic."""
import json
import unittest
from pathlib import Path

RESULT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULT / (name + ".json")).read_text(encoding="utf8"))


class AlignedViews(unittest.TestCase):
    def setUp(self):
        self.doc = read("middle109")
        self.groups = self.doc["groups"]

    def test_reference_and_source(self):
        d = self.doc
        self.assertEqual((d["lag"], d["block"], d["batch"]), (7, 3, 8))
        self.assertEqual((d["draws"], d["seed"]), (8000, 109031))
        self.assertEqual(d["modes"], ["raw", "prefix", "dual", "align", "zero", "position"])
        ref = read("direction108")["groups"]
        self.assertEqual(set(self.groups), {"zh", "en"})
        for lang, r in self.groups.items():
            old = ref[lang]
            self.assertEqual(r["segments"], 1024)
            self.assertEqual(r["units"], old["units"])
            self.assertEqual(r["q"]["accounts"], old["accounts"])
            self.assertEqual(r["q"]["wrong"][0], old["misses"][0])
            self.assertAlmostEqual(r["q"]["token_ce"][0], old["token_ce"][0], places=7)

    def test_matched_differences(self):
        pairs = [[3, 0], [2, 0], [1, 0], [4, 0], [3, 4], [3, 2], [5, 0], [5, 3]]
        self.assertEqual(self.doc["contrasts"], pairs)
        for g in self.groups.values():
            for p in [g["q"], g["f"]]:
                self.assertEqual(len(p["segment_ce"]), 6)
                self.assertEqual(len(p["delta"]), len(pairs))
                self.assertEqual(len(p["ci"]), len(pairs))
                for (i, j), d, (lo, hi) in zip(pairs, p["delta"], p["ci"]):
                    self.assertAlmostEqual(d, p["segment_ce"][i] - p["segment_ce"][j], places=11)
                    self.assertLessEqual(lo, d)
                    self.assertLessEqual(d, hi)
                self.assertLess(p["delta"][1], 0)
                self.assertAlmostEqual(p["retained"], p["delta"][0] / p["delta"][1])
            self.assertAlmostEqual(g["difference"], g["q"]["delta"][0] - g["f"]["delta"][0])
            lo, hi = g["ci"]
            self.assertLessEqual(lo, g["difference"])
            self.assertGreaterEqual(hi, g["difference"])

    def test_original_decision(self):
        en, tw = self.groups["en"]["q"], self.groups["zh"]["q"]
        conditions = [
            en["delta"][0] <= -0.008, en["ci"][0][1] < 0, tw["delta"][0] <= 0,
            en["wrong"][3] <= en["wrong"][0], tw["wrong"][3] <= tw["wrong"][0]
        ]
        self.assertEqual(conditions, [False, False, True, True, False])
        self.assertEqual(all(conditions), self.doc["passed"])
        self.assertAlmostEqual(en["retained"], 0.23512, places=5)


if __name__ == "__main__":
    unittest.main()
