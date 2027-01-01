"""Recompute published counts. Private individual-record resampling is not possible from totals."""
from pathlib import Path
import json
import math
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def data(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


class Exposure(unittest.TestCase):
    def test_sessions(self):
        x = data("exposure102")
        m = x["meta"]
        self.assertEqual(m["n_unique"], sum(m["per_arm"]) - m["both"])
        self.assertEqual(m["n"], m["pool"] - m["before"])
        for key in ("primary", "common_sessions", "no_old_sessions", "uncapped"):
            block = x[key]
            diff = []
            for arm in ("not_drawn", "drawn"):
                row = block[arm]
                rates = [100 * n / row["units"] for n in row["edits"]]
                for got, want in zip(row["cer"], rates):
                    self.assertAlmostEqual(got, want)
                diff.append([rates[0] - rate for rate in rates[1:]])
            for i in range(2):
                self.assertAlmostEqual(block["gap"][i], diff[0][i] - diff[1][i])
                self.assertLess(block["ci"][i][0], 0)
                self.assertGreater(block["ci"][i][1], 0)
        original = x["primary"]
        self.assertEqual(sum(original[k]["n"] for k in ("not_drawn", "drawn")), m["n"])
        for arm in ("units", "n"):
            self.assertEqual(original["drawn"][arm], x["first_half"][arm] + x["second_half"][arm])
        self.assertEqual(original["drawn"]["edits"],
                         list(map(sum, zip(x["first_half"]["edits"], x["second_half"]["edits"]))))
        self.assertFalse(x["follow_up"])
        self.assertLess(original["gap"][0], 2.8)

    def test_repeat_totals(self):
        tw = data("repeat102")["tw"]
        primary, joined = (sum(int(k) * v["n"] for k, v in tw[name].items())
                           for name in ("primary", "joined"))
        self.assertEqual(primary + joined, sum(int(k) * v["n"] for k, v in tw["total"].items()))
        self.assertEqual(tw["total"]["0"]["n"], 68)
        for name in ("primary", "joined", "total", "sources"):
            rows = list(tw[name].values())
            for key in ("units", "n"):
                self.assertEqual(sum(r[key] for r in rows), tw["main"]["stats"][key])
            for i in range(2):
                self.assertEqual(sum(r["edits"][i] for r in rows), tw["main"]["stats"]["edits"][i])
            for r in rows:
                self.assertAlmostEqual(r["delta_pp"], 100 * (r["edits"][0] - r["edits"][1]) / r["units"])

    def test_sensitivity_and_units(self):
        edit = data("repeat102")
        token = data("last102")
        self.assertEqual(token["models"], edit["models"])
        self.assertEqual(token["unit"], "nat/token")
        for name in ("main", "only_primary"):
            a, b = (x["tw"][name] for x in (edit, token))
            self.assertEqual(a["stats"]["n"], b["stats"]["n"])
            self.assertEqual(a["accounts"], b["accounts"])
            self.assertLess(b["ci"][0][1], 0)
            self.assertEqual(len(b["ci"]), len(b["estimate"]))
        self.assertLess(edit["tw"]["main"]["ci"][0][1], 0)
        interval = edit["tw"]["only_primary"]["ci"][0]
        self.assertLess(interval[0], 0)
        self.assertGreater(interval[1], 0)
        for x, value in [(edit, "delta_pp"), (token, "delta")]:
            e = x["en"]
            a = e["by_primary"]
            self.assertEqual(a["6"]["n"] + a["5"]["n"], 2497)
            self.assertAlmostEqual(e["contrast"], a["6"][value] - a["5"][value])
            self.assertLess(e["text_interval"][0], 0)
            self.assertGreater(e["text_interval"][1], 0)

    def test_last_draw(self):
        x = data("last102")
        hist = x["tw"]["last_primary_twice"]
        self.assertEqual(sum(r["n"] for r in hist.values()), 6763)
        for r in hist.values():
            c = r["character"]
            self.assertEqual(r["n"], c["n"])
            self.assertEqual(r["n"], r["token"]["n"])
            self.assertAlmostEqual(c["delta_pp"], 100 * (c["edits"][0] - c["edits"][1]) / c["units"])
        rows = [v["token"] for v in hist.values()] + list(x["en"]["by_primary"].values())
        rows.extend(x["tw"][k]["stats"] for k in ("main", "only_primary"))
        for row in rows:
            for loss, rate in zip(row["loss"], row["mean"]):
                self.assertAlmostEqual(loss / row["tokens"], rate)
            self.assertAlmostEqual(row["delta"], row["mean"][0] - row["mean"][1])


class GroupedScales(unittest.TestCase):
    def test_scale_budget(self):
        x = data("scale103")
        self.assertTrue(x["matched_order"])
        arms = x["runs"]
        self.assertEqual(arms["group"]["numel"] * 128, 44040192)
        self.assertEqual(4 * (arms["group"]["numel"] - arms["row"]["numel"]), 1080 * 1024)
        for r in arms.values():
            self.assertEqual(r["steps"] * 8, 1024)
            low, high, sd = r["gains"]
            self.assertTrue(low > .95 and high < 1.05 and 0 < sd < .05)
            self.assertEqual(r["beyond05"], 0)
            values = [low] + r["quantiles"] + [high]
            self.assertEqual(values, sorted(values))

    def test_scale_gate(self):
        x = data("scale103")["check"]
        blocks = list(x["by_lang"].values())
        self.assertEqual(sum(r["groups"] for r in blocks), 1177)
        self.assertEqual(sum(r["n"] for r in blocks), 2048)
        for r in blocks:
            self.assertAlmostEqual(r["difference"][0], r["CE"][2] - r["CE"][1])
            self.assertGreater(r["top_errors"][2], r["top_errors"][0])
            self.assertTrue(all(0 <= n <= r["tokens"] for n in r["top_errors"]))
        mean, low, high = x["macro"]
        self.assertAlmostEqual(mean, math.fsum(r["difference"][0] for r in blocks) / 2)
        safe = all(r["CE"][2] <= r["CE"][0] and r["top_errors"][2] <= r["top_errors"][0] for r in blocks)
        self.assertEqual(safe, x["no_regression"])
        self.assertEqual(x["passed"], mean <= -.005 and high < 0 and safe)
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertFalse(x["passed"])
