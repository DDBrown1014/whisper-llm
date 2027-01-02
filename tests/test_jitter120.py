import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))


class SameBatch(unittest.TestCase):
    def test_direction(self):
        x = load("jitter120.json")
        self.assertTrue(x["unit_same"] and x["first128"])
        self.assertEqual(x["protocol"], 8300985115)
        d = x["paired"]
        for k in ("change", "nonzero"):
            self.assertEqual([a + b for a, b in zip(d["first"][k], d["later"][k])], d["all"][k])
        full, n, bfloat, total, codes, count = d["all"]["change"]
        self.assertEqual(full, n)
        self.assertEqual(n, 128 * 12 * 3000 * 80)
        self.assertEqual(total, n)
        self.assertLess(bfloat / total, .00005)
        self.assertAlmostEqual(codes / count, .15675211, places=7)
        m = d["mean"]
        self.assertAlmostEqual(m[6], m[1] - m[0])
        self.assertAlmostEqual(m[7], m[3] - m[2])
        self.assertAlmostEqual(m[8], m[4] - m[0])
        for bottom, expected, top in zip(d["lo"], m, d["hi"]):
            self.assertTrue(bottom < expected < top)
        checks = dict(nonzero=d["all"]["nonzero"][2] >= 96, alignment=min(m[0], m[2]) > 0,
                      low=min(d["lo"][6:8]) > 0, magnitude=m[6] >= .005,
                      recovered=m[6] >= .05 * (1 - m[0]) > 0)
        self.assertEqual(checks, d["checks"])
        self.assertTrue(d["passed"] and all(checks.values()))

    def test_cost(self):
        x = load("cost120.json")
        self.assertEqual(x["protocol"], 8301071996)
        self.assertEqual(x["groups"] - x["warmup"], 120)
        a, b = load("jitter120.json")["paired"], x["paired"]
        self.assertAlmostEqual(b["means"][0], a["mean"][5])
        self.assertAlmostEqual(b["means"][1], a["mean"][2])
        for i in range(3):
            quantiles = [q[i] for q in b["quantiles"]]
            self.assertEqual(quantiles, sorted(quantiles))
            self.assertEqual(quantiles[3], b["medians"][i])
        r = sum(b["means"][:3]) / 3
        t = b["timing"][0] / b["timing"][1]
        self.assertAlmostEqual(b["R"], r)
        self.assertAlmostEqual(b["t"], t)
        self.assertAlmostEqual(b["threshold"], t / (2 + t))
        self.assertEqual(b["passed"], (1 + r) / 2 < (1 + t) / (2 + t))
        self.assertFalse(b["passed"])
        self.assertTrue(max(b["dominated"]) <= b["dominant_any"] <= sum(b["dominated"]))
