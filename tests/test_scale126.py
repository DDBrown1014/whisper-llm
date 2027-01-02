"""Arithmetic checks for the study of asymmetric scale derivatives."""
import json
import math
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf8"))


class ScaleTests(unittest.TestCase):
    def test_homogeneity(self):
        v = np.unique(np.r_[np.arange(-12, 12.01, 1/32), -7., 7., 8.,
                            np.nextafter(np.array([-7., 7., 8.]), -np.inf)])
        q = np.clip(np.floor(v), -7, 7)
        d = (v >= -7) & (v < 8)
        old = q - v * ((v >= -7) & (v < 7))
        new = q - v * d
        np.testing.assert_array_equal(v * d + new, q)
        np.testing.assert_array_equal(old - new, v * ((v >= 7) & d))
        np.testing.assert_array_equal(new[v == 7.], 0.)
        np.testing.assert_array_equal(new[v == 8.], 7.)

    def test_endpoint_guards(self):
        a = read("scale126a")
        control = read("rounding124c")
        self.assertEqual(a["protocol"], 8304173567)
        self.assertEqual(a["models"], ["othercv143", "same124", "match126"])
        self.assertEqual((a["draws"], a["seed"]), (8000, 126091))
        self.assertTrue(a["ordered"] and a["disjoint"])
        for m in a["models"][:2]:
            self.assertEqual(a["per_model"][m], control["per_model"][m])
        n = a["train"]["match126"]
        self.assertEqual((n["seed"], n["steps"], n["verified"]), (101093, 256, 675840))
        self.assertEqual(n["n_unique"], control["n_unique"])
        self.assertEqual(n["first_others"], 338)
        g = n["gradient"]
        self.assertEqual(g["sign_n"], 96 * 256)
        self.assertEqual(g["sign"], 2997)
        self.assertAlmostEqual(100 * g["band"] / g["positions"], .3173, places=4)
        self.assertGreater(g["five"][2], .35)
        for stat in a["relative_step_pct"].values():
            blocks = stat["abs_per_block"]
            self.assertEqual(len(blocks), 12)
            self.assertAlmostEqual((6*sum(blocks[:6]) + 10*sum(blocks[6:])) / 96, stat["mean"], places=7)
            self.assertLessEqual(stat["mean"], stat["rms"])
            self.assertLessEqual(stat["rms"], stat["five"][-1])
        self.assertEqual(a["relative_step_pct"]["b_a"]["over01"], 2)

    def test_main_difference(self):
        a = read("scale126a")
        keys = ["tw", "iv", "en"]
        old, new = [a["per_model"][m] for m in a["models"][1:]]
        for k, m in enumerate(a["models"]):
            ce = np.average([a["per_model"][m][key]["mean"] for key in keys], weights=[1, 1, 2], axis=0)
            np.testing.assert_allclose(a["weighted"][k][:3], [ce[4], ce[5], ce[4] - ce[5]], atol=1e-11)
        diff = a["candidate_minus"]["same124"]
        np.testing.assert_allclose(diff["delta"], np.subtract(a["weighted"][2], a["weighted"][1]))
        groups = [new[k]["mean"][4] <= old[k]["mean"][4] for k in keys]
        counts = [new[k]["counts"][1] <= old[k]["counts"][1] for k in keys]
        rule = diff["ci95"][0][1] < 0 and diff["delta"][0] <= -.002
        base = a["weighted"][2][0] <= a["weighted"][0][0]
        self.assertEqual(a["rule_groups"], groups)
        self.assertEqual(a["rule_counts"], counts)
        self.assertEqual(a["rule_q"], rule)
        self.assertEqual(a["passed"], rule and base and all(groups + counts))
        self.assertFalse(a["passed"])

    def check_table(self, obj):
        r = obj["table"]
        self.assertEqual(len(r), 13)
        for z in r:
            self.assertAlmostEqual(np.average(z["means"], weights=[1, 1, 2]), z["weighted"])
            self.assertAlmostEqual(z["minus_base"][0], z["weighted"] - r[0]["weighted"])
            self.assertEqual([x[1] for x in z["quantities"]], [x[1] for x in r[0]["quantities"]])
        for i, c in enumerate(obj["contrasts"]):
            old, new, a, b = [r[i+j] for j in (1, 4, 7, 10)]
            self.assertEqual([z["code"] for z in (old, new, a, b)], ["old", "new", "random1", "random2"])
            self.assertTrue(all(z["level"] == c["level"] for z in (old, new, a, b)))
            avg = (a["weighted"] + b["weighted"])/2
            self.assertAlmostEqual(c["new_old"][0], new["weighted"] - old["weighted"])
            self.assertAlmostEqual(c["new_base"][0], new["weighted"] - r[0]["weighted"])
            self.assertAlmostEqual(c["new_random"][0], new["weighted"] - avg)
            self.assertAlmostEqual(c["old_random"][0], old["weighted"] - avg)
            self.assertEqual(c["passed"], c["new_old"][2] < 0 and c["new_base"][0] < 0 and c["new_random"][0] < 0)
        self.assertEqual(obj["passed"], all(z["passed"] for z in obj["contrasts"]))

    def test_direction_check(self):
        b = read("scale126b")
        self.assertEqual((b["protocol"], b["segments"], b["seed"], b["seed_random"]), (8304421831, 2304, 126142, 126141))
        self.assertTrue(b["ordered"] and b["reference"] and b["disjoint"])
        self.check_table(b)
        self.assertGreater(b["cos"][0][1], .95)
        self.assertFalse(b["passed"])
        rows = (ROOT / "docs" / "scale126.md").read_text(encoding="utf8").splitlines()
        for i, scale in enumerate([.005, .010, .020]):
            numbers = [b["table"][i+j]["weighted"] for j in (1, 4, 7, 10)]
            expected = "| " + format(scale, ".3f") + " | " + " | ".join(format(x, ".6f") for x in numbers)
            self.assertTrue(any(row.startswith(expected + " | ") for row in rows))

    def test_reversed_halves(self):
        b, x = read("scale126b"), read("scale126x")
        self.assertEqual(x["protocol"], 8304534780)
        self.assertTrue(x["repeat_identical"])
        self.assertEqual(x["passed"], b["passed"])
        self.assertLess(b["elapsed"] + x["elapsed"], 1800)
        self.check_table(x["reverse"])
        self.check_table(x["summary"])
        for side in ("original_concentration", "reverse_concentration"):
            for v in x[side]:
                self.assertTrue(1 <= v["neff"] <= 96)
                self.assertAlmostEqual(v["max_abs"] * 2, v["max_log_percent"])
                self.assertLessEqual(v["max_abs"], math.sqrt(96))
        for lhs, rhs, both in zip(b["table"], x["reverse"]["table"], x["summary"]["table"]):
            np.testing.assert_array_equal(np.add(lhs["quantities"], rhs["quantities"]), both["quantities"])
            np.testing.assert_allclose((np.asarray(lhs["means"]) + rhs["means"])/2, both["means"])
        for k in (0, 1):
            np.testing.assert_allclose(x["cos_folds"][k+2], 1.)
