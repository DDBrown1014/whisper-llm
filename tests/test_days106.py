"""Compare original and daily paired analyses, without per-record labels or dates."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


class DayClusters(unittest.TestCase):
    def compare(self, series):
        current = json.loads((ROOT / f"days106{series}.json").read_text(encoding="utf-8"))
        source = json.loads((ROOT / f"source106{series}.json").read_text(encoding="utf-8"))
        for k in ["seed", "draws", "series", "seeds"]:
            self.assertEqual(current[k], source[k])
        for key, counts in [("iv", (1038, 728, 113, 34, 710, 1037, 356)),
                            ("strict", (118, 103, 64, 7, 80, 117, 37))]:
            r = current["rows"][key]
            s = source["rows"][key]
            self.assertEqual((r["n"], r["urls"], r["days"], r["largest"], r["prior5966"],
                              r["sampled8887"], r["initial2986"]), counts)
            self.assertEqual((r["n"], r["urls"]), (s["n"], s["accounts"]))
            self.assertLessEqual(r["effective"], r["days"])
            self.assertEqual(r["outside_both"], 1)
            for metric, value_key, ci_key in [("edits", "delta", "ci"), ("ce", "paired", "paired_ci")]:
                v = r[metric]
                ref = s["relative"][metric]
                expected = s[value_key] + ref["delta"][-2:]
                self.assertAlmostEqual(v["delta"][2], v["delta"][3]-v["delta"][4])
                for x, y in zip(v["delta"], expected, strict=True):
                    self.assertAlmostEqual(x, y)
                for x, y in zip(v["url_ci"], s[ci_key] + ref["ci"][-2:], strict=True):
                    for i in (0, 1):
                        self.assertAlmostEqual(x[i], y[i])
                self.assertEqual(len(v["day_ci"]), 5)
                for a, b in v["day_ci"]:
                    self.assertLess(a, b)
        return current["rows"]

    def test_short(self):
        rows = self.compare("b")
        self.assertLess(rows["iv"]["edits"]["day_ci"][3][1], 0)
        self.assertGreater(rows["strict"]["edits"]["day_ci"][3][1], 0)
        self.assertLess(rows["strict"]["ce"]["url_ci"][2][1], 0)
        self.assertGreater(rows["strict"]["ce"]["day_ci"][2][1], 0)

    def test_long(self):
        rows = self.compare("c")
        self.assertEqual([rows[k]["n"] for k in ("iv", "strict")], [1038, 118])
