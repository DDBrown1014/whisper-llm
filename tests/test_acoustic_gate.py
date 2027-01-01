import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import acoustic_gate as g


class TestAcousticGate(unittest.TestCase):
    def test_feature_examples(self):
        self.assertAlmostEqual(20*np.log10(g.rms([0, 0, .4, .4])/.4), -3.01029995664)
        self.assertAlmostEqual(g.energy_range(np.arange(10)), 7.2)
        self.assertEqual(g.features(np.zeros(8000), -3.), [.5, 0., .5, 0., 3.])
        self.assertAlmostEqual(g.features(np.r_[np.zeros(480), np.ones(320)], 0)[2], .01)
        with self.assertRaises(ValueError):
            g.features([0.]*399, 0.)

    def test_sum_loss_and_intercept(self):
        w = g.logistic([[-1.], [1.]], [0, 1])
        self.assertAlmostEqual(w[0], 0.)
        self.assertAlmostEqual(w[1], .67483161, places=6)
        self.assertAlmostEqual(w[1] * (1 + np.exp(w[1])), 2., places=6)
        self.assertAlmostEqual(g.logistic([[0.]]*4, [0, 1, 1, 1])[0], np.log(3.))
        with self.assertRaises(ValueError):
            g.logistic([[1.]], [1])

    def test_ties_and_missing_classes(self):
        self.assertEqual(g.auc_interval([0., 0., 1.], [-1, 1, 0], draws=50)["auc"], .5)
        self.assertEqual(g.auc_interval([0., .3], [0, -1])["auc"], None)
        with self.assertRaises(ValueError):
            g.auc_interval([0., np.nan], [-1, 1])

    def test_matches_direct_pair_enumeration(self):
        x = np.array([1, 2, 5, 5, 3, 3, 2, 4, 1])
        d = np.array([-1, -1, 1, -3, 0, 1, 0, 1, 2])
        def direct(idx):
            values = [(x[i] > x[j]) + .5*(x[i] == x[j])
                      for i in idx if d[i] < 0 for j in idx if d[j] > 0]
            return np.mean(values) if values else np.nan
        out = g.auc_interval(x, d, seed=62, draws=315)
        rng = np.random.default_rng(62)
        direct_auc = [direct(i) for i in rng.integers(0, len(x), (315, len(x)))]
        self.assertAlmostEqual(out["auc"], direct(range(len(x))))
        self.assertEqual(out["valid_draws"], int(np.isfinite(direct_auc).sum()))
        np.testing.assert_allclose(out["ci95"], np.nanpercentile(direct_auc, [2.5, 97.5]))

    def test_ineligible_and_unchanged_cost(self):
        make = lambda i, e, x, a, b: {"pos": i, "units": 10, "en": e, "feat": [x, 0., 0., 0., 0.], "err": [a, b]}
        r = [make(0, 1, 2, 6, 4), make(1, 1, 0, 4, 5), make(2, 0, 100, 1, 10), make(3, 1, 2, 2, 2)]
        model = g.fit(r)
        self.assertEqual(model["rows"], 2)
        self.assertEqual(model["mean"][0], 1.)
        ans = g.check(r, model, draws=100)
        self.assertEqual((ans["passes"], ans["wasted"], ans["eligible"]), (2, 1, 3))
        self.assertEqual((ans["auc"], ans["baseline_edits"], ans["gated_edits"]), (1., 13, 11))
        self.assertAlmostEqual(ans["excess_pp"], 100*(-2 + 2/3)/40)
        with self.assertRaises(ValueError):
            g.check(r + [r[0]], model)

    def test_stop_rule(self):
        good = {"ci95": [.5001, .8]}
        for bad in (.5, .49999, None):
            self.assertFalse(g.passes({"clean": good, "difficult": {"ci95": [bad, .9]}}))
        self.assertFalse(g.passes({"clean": good}))
        self.assertTrue(g.passes({"clean": good, "difficult": good}))
