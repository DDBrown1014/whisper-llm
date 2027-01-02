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
    def check_series(self, name, protocol=8301462299):
        obj = read(name)
        self.assertEqual(obj["protocol"], protocol)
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

    def test_batch_period(self):
        series = self.check_series("stability122.json", protocol=8302353134)
        self.assertEqual(series["seed"], 122051)
        models = series["models"]
        ref = read("stability121.json")["models"]
        for key in ("othercv143", "maskdxb106"):
            self.assertEqual(models[key], ref[key])
        base, control, new = [models[k] for k in ("othercv143", "maskdxb106", "batch122")]
        x, old = new["rows"][0], base["rows"][0]
        primary = (x["score"] < control["rows"][0]["score"] and
                   all(a <= b for a, b in zip(x["edits"], old["edits"])) and
                   x["edits"] != old["edits"] and x["wrong"] <= 1 and x["caps"] == 0)
        second = new["mean"] < min(base["mean"], control["mean"])
        self.assertEqual(series["advance"], dict(primary=primary, secondary=second,
                                                 both=primary and second))
        self.assertFalse(primary)
        self.assertEqual(x["edits"], [344, 439, 238])
        for k, ref_key in (("matched", "maskdxb106"), ("baseline", "othercv143")):
            test = series["comparisons"][k]
            self.assertEqual(test["candidate"], ["batch122"])
            self.assertEqual(test["control"], [ref_key])
            self.assertFalse({"pooled", "primary"} & set(test))

    def test_update_cost(self):
        from math import cos, pi
        cost = read("period122.json")
        train = cost["training"]
        self.assertEqual(train["protocol"], 8302353134)
        self.assertTrue(train["same_schedule"])
        steps = train["steps"]
        self.assertEqual(steps, 3072)
        self.assertEqual(train["updates"] * 2, steps)
        self.assertEqual(train["ctlnorm"], steps)
        self.assertEqual(train["clipped"], train["updates"])
        self.assertEqual(train["betas"], [[0.90, 0.98]] * 6)
        rates = [2.8e-6 * min(1., i / 120) * (.065 + .935 * (1 + cos(i * pi / steps)) / 2)
                 for i in range(1, steps + 1)]
        merged = [a + b for a, b in zip(rates[::2], rates[1::2])]
        self.assertAlmostEqual(train["rate_sum"], sum(merged), places=13)
        self.assertAlmostEqual(train["rate_sum"], sum(rates), places=13)
        for i, seq in enumerate(zip(*train["quantiles"])):
            self.assertEqual(tuple(sorted(seq)), seq)
            self.assertTrue(seq[0] <= train["means"][i] <= seq[-1])
        self.assertGreater(train["quantiles"][0][0], 1)
        self.assertGreaterEqual(train["quantiles"][0][2], 1)
        self.assertEqual(train["verified"], 675840)
        self.assertEqual(cost["head"]["training"], 12000)
        self.assertLess(cost["head"]["seconds"], 600)
        self.assertLess(train["elapsed"] + train["precheck"], 65 * 60)

    def test_packed_code_transitions(self):
        move = read("period122.json")["movement"]
        self.assertEqual(move["order"], [-1, 0, 1])
        self.assertEqual(move["start"], "othercv143")
        self.assertEqual(move["protocol"], 8302519974)
        counts = move["counts"]
        self.assertEqual(set(counts), {"batch122", "stable121", "maskdxb106"})
        for sub in counts.values():
            for name, size in zip(("encoder", "decoder", "all"), (18874368, 25165824, 44040192)):
                c = sub[name]
                m = c["matrix"]
                self.assertEqual([len(r) for r in m], [3, 3, 3])
                self.assertTrue(all(type(n) is int and n >= 0 for row in m for n in row))
                self.assertEqual(sum(map(sum, m)), size)
                self.assertEqual(c["n"], size)
                self.assertEqual(m[1][0] + m[1][2], c["zero_to_active"])
                self.assertEqual(m[0][1] + m[2][1], c["active_to_zero"])
                self.assertEqual(m[0][2] + m[2][0], c["sign_flip"])
                self.assertEqual(size - sum(m[i][i] for i in range(3)), c["changed"])
                self.assertAlmostEqual(c["rate_pct"], 100 * c["changed"] / size)
                before = counts["batch122"][name]["matrix"]
                self.assertEqual(list(map(sum, m)), list(map(sum, before)))
            for i in range(3):
                for j in range(3):
                    self.assertEqual(sub["all"]["matrix"][i][j],
                                     sum(sub[k]["matrix"][i][j] for k in ("encoder", "decoder")))
        delta = {key: arm["all"]["changed"] for key, arm in counts.items()}
        self.assertEqual(delta, dict(maskdxb106=18714, stable121=18065, batch122=28893))
        self.assertAlmostEqual(move["ratio"], delta["batch122"] / delta["maskdxb106"])
