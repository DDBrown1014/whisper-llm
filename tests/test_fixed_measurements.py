import json
from pathlib import Path
from statistics import mean, stdev
import unittest

ROOT = Path(__file__).resolve().parents[1]
UNITS = [2221, 3090, 1232]
WEIGHTS = [50., 25., 25.]


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))


def rate(row):
    return sum(w * count / n for w, count, n in zip(WEIGHTS, row["edits"], UNITS))


def average(models, keys, repeated):
    span = slice(1, None) if repeated else slice(0, 1)
    rows = [row for key in keys for row in models[key]["rows"][span]]
    counts = [mean(seq) for seq in zip(*(row["edits"] for row in rows))]
    return [100 * v / n for v, n in zip(counts, UNITS)] + [mean(rate(row) for row in rows)]


class FixedMeasurements(unittest.TestCase):
    def check_series(self, name):
        obj = read(name)
        self.assertEqual(obj["protocol"], 8301462299)
        self.assertEqual(obj["units"], UNITS)
        self.assertTrue(obj["same_inputs"] and obj["ordered"])
        models = obj["models"]
        for item in models.values():
            rows = item["rows"]
            self.assertEqual([r["seed"] for r in rows], [0, *range(119011, 119016)])
            for r in rows:
                self.assertAlmostEqual(rate(r), r["score"])
                self.assertTrue(0 <= r["changed"] <= min(563, r["abs_delta"]))
                self.assertTrue(0 <= r["wrong"] <= 563 and 0 <= r["caps"] <= 563)
            self.assertEqual(rows[0]["changed"], 0)
            self.assertAlmostEqual(mean(r["score"] for r in rows[1:]), item["mean"])
            self.assertAlmostEqual(stdev(r["score"] for r in rows[1:]), item["sd"])
            self.assertAlmostEqual(mean(r["changed"] for r in rows[1:]), item["sensitivity"])
        for row, old in zip(models["othercv143"]["rows"], read("stability119.json")["rows"]):
            self.assertEqual(row["edits"], [old[k]["edits"] for k in ("tw", "en", "cv")])
            self.assertEqual(row["changed"], old["all"]["changed"])
        for comp in obj["comparisons"].values():
            for label in ("reference", "perturbed", "primary", "pooled"):
                if label not in comp:
                    continue
                data = comp[label]
                pooled = label in ("primary", "pooled")
                self.assertEqual(data["groups"], 3 if pooled else 5)
                self.assertEqual(data["seed"], 121051 if pooled else obj["seed"])
                self.assertEqual(data["draws"], 8000)
                self.assertEqual(data["clips"], 563)
                repeated = label in ("perturbed", "pooled")
                baseline = average(models, comp["control"], repeated)
                new = average(models, comp["candidate"], repeated)
                for i, (before, after) in enumerate(zip(baseline, new)):
                    self.assertAlmostEqual(data["control"][i], before)
                    self.assertAlmostEqual(data["candidate"][i], after)
                    self.assertAlmostEqual(data["delta_pp"][i], after - before)
                    lo, hi = data["ci95_pp"][i]
                    self.assertLessEqual(lo, hi)
        return obj

    def test_long(self):
        series = self.check_series("stability119c.json")
        self.assertEqual(series["seed"], 119131)
        pairs = series["comparisons"]
        self.assertEqual(pairs["main"]["control"], ["orig212", "orig221"])
        self.assertEqual(pairs["main"]["candidate"], ["mask212", "mask221"])
        self.assertEqual(pairs["baseline"]["control"], ["othercv143"])
        self.assertEqual(pairs["baseline"]["candidate"], pairs["main"]["candidate"])
        formal = read("paired106c.json")
        for a, b in zip(pairs["main"]["reference"]["delta_pp"], formal["joint"]["delta_pp"]):
            self.assertAlmostEqual(a, b)

    def test_short(self):
        series = self.check_series("stability121.json")
        self.assertEqual(series["seed"], 121052)
        models = series["models"]
        base, control, new = [models[k] for k in ("othercv143", "maskdxb106", "stable121")]
        x = new["rows"][0]
        old = base["rows"][0]
        primary = (x["score"] < control["rows"][0]["score"] and
                   all(a <= b for a, b in zip(x["edits"], old["edits"])) and
                   x["edits"] != old["edits"] and x["wrong"] <= 1 and x["caps"] == 0)
        secondary = (new["mean"] < min(base["mean"], control["mean"])
                     and new["sensitivity"] < base["sensitivity"])
        self.assertEqual(series["advance"], dict(primary=primary, secondary=secondary,
                                                 both=primary and secondary))
