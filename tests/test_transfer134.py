from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.transfer134 import audit, BLOCKS


def sample():
    return [dict(lang=l, block=b, topic=i//4 if b in BLOCKS[:2] else None,
                 before=True, reason="complete")
            for l in ("tw", "en") for b in BLOCKS for i in range(48 if b in BLOCKS[:2] else 12)]


class Transfer(unittest.TestCase):
    def test_controls(self):
        x = sample()
        self.assertFalse(audit(x)["passed"])
        for j in range(4):
            x[48+j]["reason"] = ("absent", "name", "uncertain", "name")[j]
        a = audit(x)
        self.assertTrue(a["passed"])
        g = a["groups"]["tw"]
        self.assertEqual(g["close"]["strict"], 44)
        self.assertEqual(g["close"]["explicit_only"], 47)
        self.assertEqual(g["close"]["held_name"], 2)
        self.assertEqual(g["six_close"]["strict"], 20)
        self.assertEqual(g["close"]["interval_pp"][1], 0)
        self.assertFalse(g["at_four_percent"])
        x[120]["reason"] = "name"
        self.assertFalse(audit(x)["passed"])

    def test_closed_and_invariants(self):
        x = sample()
        x[0].update(before=False, reason="closed")
        self.assertEqual(audit(x)["groups"]["all"]["support"]["baseline"], 95)
        for k, v in [("topic", True), ("before", True), ("lang", "xx"), ("reason", "miss")]:
            a = sample()
            a[0].update(x[0])
            a[0][k] = v
            with self.assertRaises(ValueError):
                audit(a)
        with self.assertRaises(ValueError):
            audit(sample()[:-1])
