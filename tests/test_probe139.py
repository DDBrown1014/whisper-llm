"""Re-evaluate cutoffs and summary arithmetic, without any recordings or weights."""
import json
import math
from pathlib import Path
import random
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


class TestEarlyMask(unittest.TestCase):
    def setUp(self):
        self.x = json.loads((ROOT / "probe139.json").read_text(encoding="utf8"))

    def test_comparison(self):
        x = self.x
        obs = x["observations"]
        self.assertEqual([r["parent"] for r in obs], ["softbase"] * 2 + ["direction"] * 2)
        self.assertEqual([r["seed"] for r in obs], x["seeds"] * 2)
        self.assertEqual(x["per_seed"]["batches"], 128)
        self.assertEqual([r["positive_mismatch"] for r in obs], [0, 0, None, None])
        for i, record in enumerate(obs):
            self.assertTrue(record["weights_unchanged"] and record["matched_schedule"])
            c = record["checks"]
            self.assertLess(c["max_rel"], 1.e-4)
            self.assertTrue(c["loss_finite"])
            self.assertEqual(c["ivod_batches"], 96)
            self.assertEqual(c["ok"], c["before"] >= 13 and 4 * c["after"] <= 3 * c["before"]
                             and c["dom_ratio"] < .5 and .5 <= c["other_ratio"] <= 1.5)
            if i < 2:
                self.assertTrue(record["control_matches"])
                self.assertEqual([c["before"], c["after"]], [39, 10 + i])
            for scale in ("raw", "clipped"):
                pair = record[scale]
                for key in ("reference", "mask"):
                    self.assertEqual(len(pair[key]["norms"]), 2)
                    self.assertTrue(all(math.isfinite(n) and n > 0 for n in pair[key]["norms"]))
                    self.assertLessEqual(abs(pair[key]["cosine"]), 1)
                self.assertAlmostEqual(pair["delta"], pair["mask"]["cosine"] - pair["reference"]["cosine"])

    def test_decision(self):
        obs = self.x["observations"]
        ok = all(r["checks"]["ok"] for r in obs)
        for field, check in (("raw", "primary"), ("clipped", "secondary")):
            passed = []
            for src, dst in zip(obs[:2], obs[2:]):
                a, b = src[field]["delta"], dst[field]["delta"]
                passed.append(a > 0 and b > 0 and 2 * b >= a)
            self.assertEqual(passed, self.x[check])
            ok = ok and all(passed)
        self.assertFalse(ok)
        self.assertEqual(ok, self.x["advance"])

    def test_historical_draws(self):
        old = self.x["old"]
        iv = old["ivod"]
        g = random.Random(90552)
        checks = dict(zip(iv["steps"], iv["insertions"]))
        count = 0
        for step in range(1, max(checks) + 1):
            count += g.random() < iv["rate"]
            if step in checks:
                self.assertEqual(count, checks[step])
        def score(row):
            return sum(a / b for a, b in zip(row, old["units"])) / 2
        self.assertEqual([old["steps"][min(range(6), key=lambda i: score(old[k][i]))]
                          for k in ("plain", "both_masks")], [12288, 8192])
        self.assertAlmostEqual(score(old["plain"][-1]), .1524556191314554)
        self.assertAlmostEqual(score(old["both_masks"][-1]), .14659441021126762)

    def test_seen_and_unseen(self):
        data = json.loads((ROOT / "residual137.json").read_text(encoding="utf8"))
        prior = json.loads((ROOT / "findings137.json").read_text(encoding="utf8"))
        for key in ("old", "new"):
            part = prior["stats"][key]
            for i, tag in enumerate(("raw", "teacher")):
                v = data[key][tag]
                self.assertAlmostEqual(v["value"], 100 * (part["edits"][2] - part["edits"][i]) / part["units"])
                self.assertTrue(0 < v["ci95"][0] <= v["value"] <= v["ci95"][1])
        self.assertAlmostEqual(data["new"]["raw"]["value"] - data["old"]["raw"]["value"],
                               prior["contrasts"]["exposure_pp"]["value"])
        self.assertEqual(prior["contrasts"]["quant_minus_teacher_pp"], data["new"]["teacher"])
