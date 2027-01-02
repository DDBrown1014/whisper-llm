from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from paired_stability import GROUPS, paired


class PairedStability(unittest.TestCase):
    def test_rates_after_averaging(self):
        v = {g: [[10, 1, 0.5], [30, 2, 3.5]] for g in GROUPS}
        v["cvdev"] = [[1, 1, 2]]
        for stratified in (True, False):
            r = paired(v, 119131, 301, stratified)
            self.assertEqual(r["clips"], 9)
            self.assertEqual(r["groups"], 5 if stratified else 3)
            self.assertEqual(r["delta_pp"], [2.5, 2.5, 100., 26.875])
            self.assertEqual(r["ci95_pp"][2], [100., 100.])
            self.assertEqual(r, paired(v, 119131, 301, stratified))

    def test_matched_units(self):
        v = {g: [[1., 0, 0], [3., 2, 2]] for g in GROUPS}
        r = paired(v, 121051, 77)
        np.testing.assert_equal(r["ci95_pp"], np.zeros((4, 2)))
        v["cvdev"] = [[0, 0, 0]]
        with self.assertRaises(ValueError):
            paired(v, 121051, 3)
        del v["cvdev"]
        with self.assertRaises(ValueError):
            paired(v, 121051, 3)

    def test_five_strata_keep_small_sources(self):
        v = {g: [[1., 0., 0.]] for g in GROUPS}
        v["twdev"] = [[1., 0., 1.]]
        self.assertEqual(paired(v, 1, 200)["ci95_pp"][0], [50., 50.])
        self.assertEqual(paired(v, 1, 200, False)["ci95_pp"][0], [0., 100.])
