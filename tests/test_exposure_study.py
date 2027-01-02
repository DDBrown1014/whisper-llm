"""Verify the boundaries and aggregate counts for the English exposure diagnostic."""
import json
import unittest
from pathlib import Path

import numpy as np
from tools import coverage137 as q


class ExposureStudy(unittest.TestCase):
    def test_at_boundaries(self):
        self.assertEqual(q.coverage(2, .1, 3, 2, .02), "supported")
        self.assertEqual(q.coverage(2, 0, 3, 0, .02), "uncertain")
        self.assertEqual(q.coverage(2, .1, 3, -2.01, .02), "uncertain")
        self.assertEqual(q.coverage(2, .1, 3, 0, -.01), "uncertain")
        self.assertEqual(q.coverage(1, .1, 2, 0, .1), "uncertain")
        self.assertEqual(q.coverage(1, .1, 1.99, 0, .1), "below")
        self.assertEqual(q.rounding(.5, .1), "primary")
        self.assertEqual(q.rounding(.25, .1), "uncertain")
        self.assertEqual(q.rounding(.24, .1), "secondary")
        self.assertEqual(q.rounding(.7, 0), "uninterpretable")

    def test_pairing_zero_and_sign(self):
        old = np.array([[100, 30, 15, 14, 17, 16, 1, 2, 3, 4, 6, 7, 8]] * 7)
        fresh = old.copy()
        fresh[:, 4] += 3
        out = q.contrast(*q.paired(old, fresh, 137042, draws=65))
        self.assertEqual(out["exposure_pp"]["ci95"], [3., 3.])
        self.assertEqual(out["exposure"], "supported")
        self.assertEqual(out["rounding"], "primary")
        self.assertAlmostEqual(out["fraction"]["value"], 4 / 6)
        self.assertAlmostEqual(out["swap_gap"]["value"], 0)
        with self.assertRaises(ValueError):
            q.paired(old, fresh[:1], 1)
        fresh[0, 1] = 0
        with self.assertRaises(ValueError):
            q.paired(old, fresh, 1)

    def test_exposure_tallies(self):
        path = Path(__file__).resolve().parents[1] / "results" / "findings137.json"
        r = json.loads(path.read_text(encoding="utf8"))
        pre = r["preflight"]
        self.assertEqual(pre["match"]["n"], [909, 2048])
        self.assertEqual(pre["match"]["exact"], 1984)
        self.assertEqual(pre["match"]["exact_share"], 1984 / 2048)
        self.assertEqual(pre["accounting"]["n_include"], 909)
        self.assertEqual(pre["accounting"]["hit_any"], 0)
        self.assertEqual([sum(g["counts"].values()) for g in pre["groups"]], [909, 2048])
        x, y = r["stats"]["new"], r["stats"]["old"]
        self.assertEqual((x["cycles"], y["cycles"]), (454, 1024))
        self.assertEqual(y["teacher_seen"]["n"], 396)
        for k in ("n", "tokens", "units", "edits"):
            np.testing.assert_equal(np.add(y["teacher_seen"][k], y["teacher_unseen"][k]), y[k])
        for s in (x, y, y["teacher_seen"], y["teacher_unseen"]):
            np.testing.assert_allclose(s["wer_pct"], np.array(s["edits"]) * 100 / s["units"], atol=1.e-12)
        gaps = np.subtract(x["wer_pct"], y["wer_pct"])
        gain = x["wer_pct"][2] - x["wer_pct"][3]
        dist = x["wer_pct"][2] - x["wer_pct"][1]
        c = r["contrasts"]
        for k, expected in (("base_gap_pp", gaps[0]), ("exposure_pp", gaps[2] - gaps[0]),
                            ("quant_minus_continuous_pp", gain), ("quant_minus_teacher_pp", dist)):
            self.assertAlmostEqual(c[k]["value"], expected, places=12)
        self.assertEqual(c["exposure"], q.coverage(gaps[2] - gaps[0], *c["exposure_pp"]["ci95"],
                                                   gaps[0], c["ratio_gap"]["value"]))
        if "fraction" in c:
            self.assertAlmostEqual(c["fraction"]["value"], gain / dist, places=12)
            self.assertEqual(q.rounding(gain / dist, c["quant_minus_teacher_pp"]["ci95"][0]), c["rounding"])
        self.assertEqual(sum(card["checks"] for card in r["compute"]), 32)
        self.assertLess(sum(card["wall"] for card in r["compute"]), 2400)
