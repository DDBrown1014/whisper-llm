"""Scalar reference and independent decision check for temporal noise shaping."""
import json
import math
import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((ROOT / "feedback116.json").read_text(encoding="utf-8"))


def temporal(values, length):
    total = 0
    previous = 0
    for i, value in enumerate(values):
        if i >= length:
            yield min(7, max(-7, math.floor(value)))
            continue
        total += min(7, max(-7, value - 0.5))
        rounded = math.floor(total + 0.5)
        yield rounded - previous
        previous = rounded


class TemporalFeedback(unittest.TestCase):
    def test_causal_reference(self):
        rng = random.Random(116013)
        inputs = [rng.randint(-56, 56) / 4 for _ in range(1500)]
        for n in (1, 12, 1499, 1500):
            answer = list(temporal(inputs, n))
            error = 0
            for i, (u, q) in enumerate(zip(inputs, answer)):
                self.assertLessEqual(abs(q), 7)
                if i == 0 or i >= n:
                    self.assertEqual(q, min(7, max(-7, math.floor(u))))
                if i < n:
                    x = min(7, max(-7, u - 0.5))
                    self.assertEqual(q, math.floor(error + x + 0.5))
                    error += x - q
                    self.assertLessEqual(abs(error), 0.5)
        for u in (-12, -7, -1, -0.1, 0, 1, 7, 8, 12):
            self.assertEqual(next(temporal([u], 1)), min(7, max(-7, math.floor(u))))

    def test_energy_and_units(self):
        self.assertEqual((DATA["projections"], DATA["draws"], DATA["batch"]), (12, 8000, 12))
        for k, r in DATA["groups"].items():
            self.assertEqual(r["checks"], [0.5, 7, 0, 0, 0])
            self.assertEqual(r["segments"], 1024)
            self.assertEqual(r["tokens"], 14770 if k == "en" else 9782)
            self.assertEqual(r["accounts"], 1024 if k == "en" else 153)
            self.assertLess(r["changed"], r["count"])
            self.assertTrue(0 <= r["count"]-8*r["windows"] <= 7*1024*12*512)
            self.assertGreater(r["single"][1], r["single"][0])
            self.assertLess(r["mean8"][1]/r["mean8"][0], 0.25)
            self.assertAlmostEqual(r["segment_ce"][1]-r["segment_ce"][0], r["delta"])

    def test_decision(self):
        ok = all(r["delta"] < 0 and r["ci"][1] < (0 if k == "en" else 0.005)
                 and r["wrong"][1] <= r["wrong"][0] and r["mean8"][1] < r["mean8"][0]
                 for k, r in DATA["groups"].items())
        self.assertEqual(ok, DATA["passed"])
        self.assertFalse(ok)
        self.assertEqual(DATA["groups"]["en"]["wrong"], [2162, 2175])
        self.assertEqual(DATA["groups"]["zh"]["wrong"], [150, 169])
