import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import trials99 as t


class AggregateTests(unittest.TestCase):
    def test_published(self):
        self.assertFalse(t.check_gate(t.load("gate.json")))
        x = t.load("trials99.json")
        s = t.check_steps(x["steps"])
        self.assertAlmostEqual(s["othercv143"][-1], 15.83536, places=4)
        t.check_screens(x["screens"])

    def test_eligible_denominator(self):
        g = t.load("gate.json")
        g["checks"]["difficult"]["coverage_eligible"] = g["checks"]["difficult"]["coverage_all"]
        with self.assertRaises(ValueError):
            t.check_gate(g)

    def test_sign_of_cost(self):
        g = t.load("gate.json")
        g["checks"]["clean"]["excess_pp"] *= -1
        with self.assertRaises(ValueError):
            t.check_gate(g)

    def test_invalid_approval(self):
        g = t.load("gate.json")
        g["proceed"] = True
        with self.assertRaises(ValueError):
            t.check_gate(g)

    def test_corrupted_pair(self):
        s = t.load("trials99.json")["steps"]
        s["pairs"][2]["delta_pp"][3] *= -1
        with self.assertRaises(ValueError):
            t.check_steps(s)

    def test_not_enough_to_beat_the_diagonal(self):
        s = t.load("trials99.json")["screens"]
        s["flipteach99"]["go"] = True
        with self.assertRaises(ValueError):
            t.check_screens(s)
