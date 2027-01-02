"""Small, deterministic paired differences with repeated group identifiers."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from paired_pipelines import compare


class Pipelines(unittest.TestCase):
    def test_cluster_and_denominator(self):
        x = np.array([[0, 3, 5, 1, 8, 6], [2, 6, 1, 2, 4, 1], [0, 1, 2, 1, 2, 1]])
        y = np.array([[1, 3, 2, 1, 3, 1], [2, 3, 0, 3, 4, 3], [4, 1, 3, 2, 4, 3]])
        z = np.array([10, 15, 5])
        r = compare(x, y, z, ["x", "x", "b"], 321, 137)
        self.assertEqual((r["groups"], r["units"], r["n"]), (2, 30, 3))

        def brute(a):
            d = (x[a] - y[a]).sum(axis=0) * 100 / z[a].sum()
            return list(d) + [(d[3] + d[5] - d[2] - d[4]) / 2]

        gen = np.random.default_rng(321)
        boot = []
        for pair in gen.integers(2, size=(137, 2)):
            ids = [i for block in pair for i in ([0, 1] if block == 0 else [2])]
            boot.append(brute(ids))
        np.testing.assert_allclose(r["delta_pp"], brute([0, 1, 2]), atol=1e-12)
        np.testing.assert_allclose(r["ci95_pp"], np.quantile(boot, [.025, .975], axis=0).T, atol=1e-12)
        r2 = compare(y, x, z, [91, 91, 3], 321, 137)
        np.testing.assert_allclose(r2["ci95_pp"], -np.asarray(r["ci95_pp"])[:, ::-1], atol=1e-12)

    def test_equal_and_unpaired(self):
        x = [[1, 1, 1, 1, 1, 1]] * 3
        y = [10, 11, 12]
        r = compare(x, x, y, [1, 2, 3], 115131, 80)
        self.assertEqual(r["ci95_pp"], [[0., 0.]] * 7)
        for wrong in (x[:2], [[-1] * 6] * 3, [[0] * 5] * 3, np.ones((3, 6))):
            with self.assertRaises(ValueError):
                compare(x, wrong, y, [1, 2, 3], 115131)
        for group in ([1], [1, 1, 1], [1.2, 1.3, 1.4]):
            with self.assertRaises(ValueError):
                compare(x, x, y, group, 115131)
