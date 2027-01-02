import json
from math import floor
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from dynamic118 import choose, evaluate, split_energy, SCALES


class StepSelection(unittest.TestCase):
    def test_clipping_and_ties(self):
        self.assertEqual(choose([-100., 0.5, 100.]), (0, 1, [-7, 0, 7]))
        self.assertEqual(choose([-0.375, 1.375]), (0., 0.875, [-1, 1]))
        for values in ([], [float("inf")], [float("nan")]):
            with self.assertRaises(ValueError):
                choose(values)

    def test_minimum(self):
        values = [i / 17 for i in range(-85, 86)]
        err, t, q = choose(values)
        self.assertLessEqual(max(map(abs, q)), 7)
        for s in SCALES:
            best = sum(min((v - .5 - i*s)**2 for i in range(-7, 8)) for v in values)
            self.assertLessEqual(err, best + 1e-10)
        weight = [(i % 3) - 1 for i in range(len(q))]
        dot = sum(w * x for w, x in zip(weight, q))
        self.assertEqual(dot * t, sum(w * (x * t) for w, x in zip(weight, q)))
        self.assertLess(err, sum((v - .5 - floor(v))**2 for v in values))

    def test_documented_result(self):
        x = json.loads((ROOT / "results" / "dynamic118.json").read_text(encoding="utf8"))
        self.assertEqual(x["protocol"], 8300553650)
        self.assertEqual(tuple(x["grid"]), SCALES)
        self.assertEqual(x["projections"], 96)
        rows = x["paired"]
        delta, passed = evaluate(rows)
        self.assertFalse(passed)
        self.assertEqual(passed, x["passed"])
        self.assertAlmostEqual(delta, x["delta"])
        self.assertTrue(0 < x["interval"][0] < delta < x["interval"][1])
        fractions = split_energy(rows)
        for k, row in rows.items():
            self.assertAlmostEqual(row["delta"], row["ce"][1] - row["ce"][0])
            self.assertEqual(row["segments"], 1536)
            self.assertLessEqual(row["better"] + row["worse"], row["segments"])
            self.assertLess(row["wrong"][0], row["wrong"][1])
            self.assertLess(row["wrong"][1], row["tokens"])
            self.assertEqual(len(row["detail"]), 4)
            flat = [s for layer in row["detail"] for s in layer]
            self.assertEqual(len(flat), 8)
            for s in flat:
                self.assertEqual(len(s), 9)
                self.assertTrue(0 < s[1] <= s[0])
                self.assertEqual(s[3], sum(s[4:]))
            ref = row["energy"] + [row["components"], row["vectors"]] + row["scales"]
            for j, expected in enumerate(ref):
                self.assertAlmostEqual(sum(s[j] for s in flat), expected, delta=1e-4)
            self.assertLess(fractions[k][1][0], fractions[k][0][0])

    def test_gate(self):
        x = {k: dict(ce=[.1, .095], wrong=[7, 7]) for k in ("tw", "iv", "en")}
        self.assertTrue(evaluate(x)[1])
        x["iv"]["wrong"][1] += 1
        self.assertFalse(evaluate(x)[1])
        x["tw"]["wrong"][1] -= 1
        self.assertTrue(evaluate(x)[1])
        x["en"]["wrong"][1] += 1
        self.assertFalse(evaluate(x)[1])
