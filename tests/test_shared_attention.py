import unittest
import numpy as np

from tools.shared_attention import SOURCES, concentration, decision, evaluate


class SharedReplay(unittest.TestCase):
    def setUp(self):
        self.x = {k: np.ones((4, 6, 6), dtype=int) for k in SOURCES}
        for a in self.x.values():
            a[:, :, 0] = 10
        self.h = np.zeros((6, 5), int)

    def test_omitting_one_condition_is_joint(self):
        for a in self.x.values():
            a[0, 0, 3] += 1
            a[0, 1, 3] -= 1
            a[1, 3, 3] += 1
        r = evaluate(self.x, draws=227, sensitivity=True)
        c = r["sensitivity"]["shared_en"]
        np.testing.assert_allclose(c["ci95_pp"], [0., 0.], atol=1e-12)
        self.assertAlmostEqual(c["without_difficult_pp"], 0.)
        self.assertAlmostEqual(c["difficult_share"], 1.)
        self.assertAlmostEqual(c["cell_share"], .25)
        self.assertIsNone(r["sensitivity"]["dual_en"]["cell_share"])
        r.pop("sensitivity")
        self.assertEqual(r, evaluate(self.x, draws=227))

    def test_arbitrary_tie_at_cut(self):
        c = concentration([-11, 10, -10, -10, 1, -2], 3)
        self.assertEqual(c["top_net_bounds"], [-31, -11])
        self.assertEqual(c["at_least_ten"], [3, 1])
        self.assertEqual(c["top_net"], -11)
        self.assertEqual(c["top_mass"], 31)
        self.assertEqual(c["mass"], 44)
        self.assertEqual(c["improvement"] - c["regression"], -c["net"])
        self.assertIsNone(concentration([0, 0], 1)["top_mass_share"])
        self.assertIsNone(concentration([9, -9], 2)["top_net_share"])
        with self.assertRaises(ValueError):
            concentration([-1, 1], 3)

    def test_joint_draws_and_six_copies(self):
        for a in self.x.values():
            a[0, :, 3] = 0
            a[1, :, 3] = 3
            a[:, :, 2] = a[:, :, 3] + 1
        r = evaluate(self.x, draws=227)
        c = r["comparisons"]["shared_en_minus_single"]
        self.assertAlmostEqual(c["delta_pp"][3][-1], 2.5)
        np.testing.assert_allclose(c["ci95_pp"][3][-1], c["ci95_pp"][3][0])
        np.testing.assert_allclose(r["comparisons"]["shared_en_minus_dual_en"]["ci95_pp"], -10.)
        self.assertEqual(c["wins"], [3] * 6)
        self.assertEqual(c["ties"], [6] * 6)
        self.assertEqual(c["losses"], [3] * 6)

    def test_anticorrelated_conditions(self):
        for a in self.x.values():
            a[0, :3, 3] = 0
            a[0, 3:, 3] = 2
        r = evaluate(self.x, draws=503)
        q = r["comparisons"]["shared_en_minus_single"]
        np.testing.assert_allclose(q["ci95_pp"][3][-1], [0., 0.], atol=1e-12)
        self.assertLess(q["ci95_pp"][3][0][0], 0)

    def test_ratios_and_gates(self):
        a = self.x["tw"]
        a[0, :, 0] = 50
        a[:, :, 3] = 0
        r = evaluate(self.x, draws=81)
        self.assertAlmostEqual(r["pct"][3][-1][0], 7.5)
        self.assertAlmostEqual(r["pct"][3][-1][2], 5.)
        self.assertTrue(decision(r, self.h, True, True)["retain"])
        self.assertFalse(decision(r, self.h, True, False)["retain"])
        self.h[2, 2] = 1
        self.assertFalse(decision(r, self.h, True, True)["retain"])
        self.h[2, 2] = 0
        self.x["cv"][0, 0, 3] = 2
        r = evaluate(self.x, draws=81)
        checks = decision(r, self.h, True, True)["checks"]
        self.assertFalse(checks["clean"])
        self.assertTrue(checks["average"])
        with self.assertRaises(ValueError):
            decision(r, self.h, False, True)

    def test_misaligned_or_invalid_input(self):
        a = self.x["tw"]
        with self.assertRaises(ValueError):
            evaluate(self.x, draws=4, strict=True)
        a[0, 2, 0] = 4
        with self.assertRaises(ValueError):
            evaluate(self.x, draws=4)
        a[0, 2, 0] = 10
        a[0, 2, 1] = -1
        with self.assertRaises(ValueError):
            evaluate(self.x, draws=4)
