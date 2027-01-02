import json
from pathlib import Path
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))


class Precision(unittest.TestCase):
    def test_cost(self):
        data = read("cost121.json")
        a, b = data["training"], data["comparison"]
        self.assertEqual((a["seed"], a["verified"]), (101093, 675840))
        self.assertTrue(a["same_schedule"] and b["same_schedule"])
        self.assertEqual(a["steps"], 3072)
        self.assertEqual(b["clipped"], [a["steps"]] * 2)
        self.assertEqual(b["precheck"], 64)
        for lo, md, hi, mx in zip(*a["quantiles"]):
            self.assertTrue(0 <= lo <= md <= hi <= mx)
        for rows, avg in zip(zip(*a["steps256"]), a["means"]):
            self.assertEqual(len(rows), 12)
            self.assertAlmostEqual(mean(rows), avg)
        s, total, extra, share = b["losses"]
        self.assertAlmostEqual(extra / total, share)
        self.assertEqual(sum(x[0] for x in b["by_256"]), s)
        self.assertEqual(s, a["steps"])
        for k in range(1, 3):
            self.assertAlmostEqual(sum(x[k] for x in b["by_256"]), b["losses"][k])
        for count, loss, added, fraction in b["by_256"]:
            self.assertEqual(count, 256)
            self.assertAlmostEqual(added / loss, fraction)
        self.assertAlmostEqual((total - extra) / s, a["means"][2], places=6)

    def test_precision(self):
        result = read("precision121.json")
        self.assertEqual(result["protocol"], 8302214238)
        self.assertEqual((result["temperature"], result["draws"], result["seed"]), (1.65, 8000, 121071))
        self.assertEqual(result["columns"],
                         ["kl", "disagree", "entropy_f", "entropy_b", "ce_f", "ce_b", "miss_f", "miss_b"])
        self.assertEqual(sum(x[1] for x in result["groups"].values()), 4608)
        sources = [("tw", .25), ("iv", .25), ("en", .5)]
        models = result["per_model"]
        self.assertEqual(set(models), {"othercv143", "maskdxb106", "stable121"})
        for model in models.values():
            for group, _ in sources:
                area = model[group]
                self.assertEqual(area["segments"], 1536)
                self.assertEqual(area["tokens"], {"tw": 15161, "iv": 97213, "en": 42754}[group])
                self.assertEqual(len(area["mean"]), 8)
                self.assertTrue(all(0 <= x <= area["tokens"] for x in area["counts"]))
                self.assertTrue(all(area["mean"][k] >= 0 for k in (0, 2, 3, 4, 5)))
                self.assertTrue(all(0 <= area["mean"][k] <= 1 for k in (1, 6, 7)))
        value = result["weighted"]
        self.assertEqual(len(value["interval"]), 8)
        for i, (x, y) in enumerate(value["interval"]):
            delta = sum(weight * (models["stable121"][key]["mean"][i] -
                                  models["maskdxb106"][key]["mean"][i]) for key, weight in sources)
            self.assertAlmostEqual(delta, value["delta"][i])
            self.assertLessEqual(x, y)
        self.assertLess(value["interval"][0][1], 0)
        self.assertLessEqual(value["interval"][1][0], 0)
        self.assertGreaterEqual(value["interval"][1][1], 0)
        self.assertTrue(all(v > 0 for v in value["delta"][2:6]))
