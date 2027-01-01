import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import routes


class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.rows, self.errors, self.dev = map(routes.load_csv, ("routes", "routing_errors", "development"))

    def check(self):
        return routes.verify(self.rows, self.errors, self.dev)

    def test_real_routing(self):
        out = self.check()
        self.assertEqual(out["candidate"], routes.DUAL)
        self.assertAlmostEqual(out["delta_pp"][routes.DUAL]["mean"], -0.45417551)
        self.assertAlmostEqual(out["correction_pp"]["fan"], 25 * 6 / 1232)
        self.assertEqual(out["correction_pp"]["office"], 0)

    def test_boundaries_and_unrounded_choice(self):
        self.assertEqual(routes.choose([-0.43] * 6), routes.SINGLE)
        self.assertEqual(routes.choose([-0.429999] * 6), routes.DUAL)
        self.assertEqual(routes.choose([-1] * 5 + [0.30]), routes.SINGLE)
        self.assertEqual(routes.choose([-1] * 5 + [0.300001]), routes.DUAL)
        with self.assertRaises(ValueError):
            routes.choose([-1] * 5 + [float("nan")])

    def test_wrong_language_sign(self):
        row = next(r for r in self.errors if r["condition"] == "fan")
        row["cv_delta"] = "6"
        with self.assertRaises(ValueError):
            self.check()

    def test_counts_and_duplicate_rejection(self):
        self.rows[0]["second_encoder"] = str(routes.N_EN)
        with self.assertRaises(ValueError):
            self.check()
        self.rows[0] = self.rows[1].copy()
        with self.assertRaises(ValueError):
            self.check()
