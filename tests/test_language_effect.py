import unittest
import numpy as np

from tools.language_effect import decompose
from tools.speech_contrasts import paired


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.n = np.array([4, 2, 3, 1])
        self.auto = np.array([[1, 0, 2, 0, 3, 1], [1, 0, 0, 1, 2, 0],
                              [0, 0, 1, 1, 1, 2], [1, 2, 2, 3, 0, 1]])
        self.known = self.auto.copy()
        self.known[0, 2] = 1
        self.known[1, 2] = 2
        self.known[3, 5] = 0
        self.flags = self.auto != self.known
        self.flags[2, 0] = True
        self.groups = np.array([1, 1, 3, 7])

    def run_case(self):
        return decompose(self.auto, self.known, self.flags, self.n, self.groups, 173, draws=101)

    def test_signed_routing_and_recombination(self):
        data = self.run_case()
        self.assertEqual(data["misroutes"], [1, 0, 2, 0, 0, 1])
        self.assertEqual(data["auto_minus_forced_edits"], [0, 0, -1, 0, 0, 1])
        self.assertEqual(data["auto_minus_forced_pp"], [0, 0, -10, 0, 0, 10])
        self.assertEqual(data["forced_more"], [0, 0, 1, 0, 0, 0])
        self.assertEqual(data["forced_fewer"], [0, 0, 1, 0, 0, 1])
        original = paired(self.auto, self.n, self.groups, 173, draws=101)
        np.testing.assert_allclose(np.add(data["forced"]["delta_pp"], data["contribution_pp"]),
                                   original["delta_pp"], atol=1e-12)

    def test_no_change(self):
        self.known = self.auto.copy()
        data = self.run_case()
        np.testing.assert_array_equal(data["contribution_ci95_pp"], np.zeros((8, 2)))
        np.testing.assert_array_equal(data["route_ci95_pp"], np.zeros((6, 2)))

    def test_group_bootstrap(self):
        z = self.run_case()
        rng = np.random.default_rng(173)
        masks = [[0, 1], [2], [3]]
        rates = []
        for ids in rng.integers(3, size=(101, 3)):
            rows = sum((masks[i] for i in ids), [])
            rates.append((self.auto[rows] - self.known[rows]).sum(0) * 100.0 / self.n[rows].sum())
        a, h, c, m, d, w = np.asarray(rates).T
        np.testing.assert_allclose(z["contribution_ci95_pp"][2],
                                   np.quantile((m + w - c - d) / 2, [.025, .975]))
        self.groups = np.array(["a", "a", "b", "c"])
        self.assertEqual(z, self.run_case())

    def test_reject_unexplained_edits_and_invalid_flags(self):
        self.flags[0, 2] = False
        with self.assertRaises(ValueError):
            self.run_case()
        self.flags = np.full(self.auto.shape, 2)
        with self.assertRaises(ValueError):
            self.run_case()
        self.flags = np.ones(4)
        with self.assertRaises(ValueError):
            self.run_case()

    def test_groups_with_cancellations(self):
        data = self.run_case()
        g, r = data["nonzero_groups"], data["nonzero_clips"]
        self.assertEqual(r["positive"][:6], [0, 0, 1, 0, 0, 1])
        self.assertEqual(r["negative"][:6], [0, 0, 1, 0, 0, 0])
        self.assertEqual(g["positive"][:6], [0, 0, 0, 0, 0, 1])
        self.assertEqual(g["negative"][:6], [0, 0, 1, 0, 0, 0])
        self.assertEqual((g["positive"][8], g["negative"][8]), (2, 0))
        self.assertEqual((r["positive"][8], r["negative"][8]), (2, 1))
        self.known[1, 2] = 1
        result = self.run_case()
        self.assertEqual(result["nonzero_groups"]["negative"][2], 0)
        self.assertEqual(result["nonzero_groups"]["positive"][8], 1)
