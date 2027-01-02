"""Recompute 115E estimates, denominator parity and comparison with 115D."""
import json
from pathlib import Path
import unittest

import numpy as np
from tools import speech_contrasts as sc


def load(suffix):
    path = Path(__file__).resolve().parents[1] / "results" / ("speech115" + suffix + ".json")
    return json.loads(path.read_text(encoding="utf8"))


class KnownLanguage115(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.d = load("e"), load("d")

    def test_fixed_budget_and_protocol(self):
        x = self.g
        self.assertEqual(x["models"], list(sc.MODELS))
        self.assertEqual(x["models"], self.d["models"])
        self.assertEqual(x["contrasts"], list(sc.CONTRASTS))
        self.assertEqual(x["protocol"], 8304113872)
        self.assertTrue(x["specified_language"])
        self.assertEqual([x[k] for k in ("clips", "packs", "batch", "reference_per_card")], [4096, 384, 16, 563])
        t = x["timing"]
        self.assertEqual([len(t[k]) for k in ("gates", "jobs", "peak")], [2, 2, 2])
        self.assertLess(sum(t["gates"]) + sum(t["jobs"]), 7200)
        self.assertLessEqual(np.sum(t["decode"]), sum(t["jobs"]))
        self.assertEqual(np.shape(t["decode"]), (6, 2))
        self.assertGreater(np.min(t["decode"]), 0)

    def test_all_point_estimates(self):
        data = self.g["known"]
        self.assertEqual(self.g["verdict"], sc.verdict(data["tw_date"], data["en_account"]))
        for tag, r in {**data, **self.g["separate_date"]}.items():
            with self.subTest(tag=tag):
                points = sc.points([r["edits"]], [r["units"]])
                self.assertNotIn("wrong", r)
                for name in ("rate_pct", "delta_pp"):
                    np.testing.assert_allclose(r[name], points[name], atol=1e-12, rtol=0)
                for k in ("exact", "caps"):
                    self.assertEqual(len(r[k]), 6)
                    self.assertTrue(all(0 <= v <= r["n"] for v in r[k]))
        self.assertEqual(data["tw_date"]["edits"], data["tw_url"]["edits"])
        self.assertEqual([data[k]["units"] for k in ("tw_date", "en_account")], [109998, 20606])
        self.assertEqual([(self.g["separate_date"][k]["n"], self.g["separate_date"][k]["units"])
                          for k in ("91", "73")], [(91, 4821), (73, 3872)])

    def test_same_recordings_combined_path_difference(self):
        for tag, x in self.g["gpu_minus_cpu"].items():
            with self.subTest(tag=tag):
                g = self.g["known"][tag]
                d = self.d[tag]["full"]
                for k in ("units", "groups", "n", "draws"):
                    self.assertEqual(x[k], d[k])
                    self.assertEqual(x[k], g[k])
                self.assertEqual([x["n"], x["draws"]], [2048, 8000])
                expected = np.subtract(g["rate_pct"], d["rate_pct"])
                np.testing.assert_allclose(expected, x["delta_pp"][:6], atol=1e-12)
                self.assertAlmostEqual(sc.differences(expected)[2], x["delta_pp"][6], places=11)
                self.assertEqual(np.shape(x["ci95_pp"]), (7, 2))
                self.assertTrue(all(lo <= hi for lo, hi in x["ci95_pp"]))
