"""Synthetic tests using count differences, without recordings."""
import unittest
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from speech_contrasts import points, paired, verdict


class PairedSpeech(unittest.TestCase):
    def test_joint_counts_and_uncertain_cost(self):
        t = [[2, 1, 4, 2, 6, 4], [4, 3, 6, 4, 8, 6]]
        r = paired(t, [4, 16], ["a", "b"], 7, 1024)
        self.assertEqual(r["edits"], [6, 4, 10, 6, 14, 10])
        self.assertEqual(r["delta_pp"], [-20, -20, -20, 30, -40, 20, 20, 20])
        self.assertEqual(r["ci95_pp"][2], [-50, -12.5])
        e = paired([[0] * 6] * 2, [1, 1], [0, 1], 2, 65)
        v = verdict(r, e)
        self.assertTrue(v["at_least_seed_gap"] and v["reproduced"])
        self.assertEqual(v["english_error"], "uncertain")
        self.assertEqual(verdict(r, r)["english_error"], "lower")

    def test_resample_clusters_and_denominators(self):
        d = [[2, 1, 5, 1, 8, 1], [9, 9, 0, 5, 0, 8], [0, 0, 0, 1, 0, 3]]
        r = paired(d, [1, 6, 2], [51, 51, 4], 115131, 257)
        merged = [[11, 10, 5, 6, 8, 9], d[2]]
        e = paired(merged, [7, 2], ["q", "p"], 115131, 257)
        self.assertEqual(r["groups"], 2)
        self.assertEqual(r["ci95_pp"], e["ci95_pp"])
        self.assertEqual(r["delta_pp"], e["delta_pp"])
        self.assertGreater(r["rate_pct"][0], 100)
        self.assertEqual(verdict(r, e)["english_error"], "higher")

    def test_failure_on_seed_gap_or_opposite_directions(self):
        for x in ([2, 2, 4, 3, 10, 9], [2, 2, 9, 3, 5, 5]):
            s = paired([x, x], [10, 10], [1, 2], 123, 72)
            self.assertFalse(verdict(s, s)["reproduced"])

    def test_full_shapes(self):
        n = 2048
        x = np.arange(n * 6).reshape(n, 6) % 19
        units = np.arange(n) % 20 + 1
        for count, seed in [(131, 115131), (1987, 115131), (2048, 115132)]:
            v = paired(x, units, np.arange(n) % count, seed)
            self.assertEqual((v["groups"], v["draws"]), (count, 8000))
            expected = x.sum(0) * 100 / sum(units)
            np.testing.assert_allclose(v["rate_pct"], expected)
            self.assertAlmostEqual(v["delta_pp"][2], (expected[3] - expected[2] + expected[5] - expected[4]) / 2)
            self.assertTrue(np.isfinite(v["ci95_pp"]).all())

    def test_invalid(self):
        for data, units in [([], []), ([[0] * 6], [0]), ([[-1] * 6], [2]), ([[3] * 5], [2]),
                            ([[.1] * 6], [1]), ([[1] * 6], [[1]])]:
            with self.assertRaises(ValueError):
                points(data, units)
        with self.assertRaises(ValueError):
            paired([[0] * 6] * 2, [1, 2], [1, 1], 7)
