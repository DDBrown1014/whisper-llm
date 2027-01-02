"""Reconstruct paired effect estimates and apply the predeclared stopping rules."""
import json
from math import sqrt
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"
SIZES = {"en": (909, 909, 12869, 9115), "iv": (1038, 728, 65124, 56218),
         "strict": (118, 103, 7003, 6054)}


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


class TrainingSources(unittest.TestCase):
    def vector(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for x, y in zip(actual, expected):
            self.assertAlmostEqual(x, y, places=10)

    def intervals(self, row, points, interval):
        self.assertEqual(len(row[points]), len(row[interval]))
        for p, (lo, hi) in zip(row[points], row[interval]):
            self.assertLessEqual(lo, p)
            self.assertLessEqual(p, hi)

    def test_transfer_sources(self):
        d = load("sources107")
        a, t = d["activation"], d["teacher"]
        self.assertEqual(a["mode"], ["floor", "half", "center", "free", "enc", "dec", "reverse"])
        self.assertEqual(t["mode"], ["floor", "teacher", "opposite", "random", "inverse"])
        for study, seed in [(a, 107031), (t, 108041)]:
            self.assertEqual(study["seed"], seed)
            self.assertEqual(study["draws"], 8000)
            for key, (n, groups, tokens, _) in SIZES.items():
                r = study["rows"][key]
                self.assertEqual((r["n"], r["accounts"], r["tokens"]), (n, groups, tokens))
                v = r["segment_ce"]
                self.assertEqual(len(v), len(study["mode"]))
                self.assertTrue(all(0 <= w <= tokens for w in r["miss"]))
                delta = [x - v[0] for x in v[1:]]
                if study is t:
                    delta.extend([v[1] - (v[3] + v[4]) / 2, v[1] - v[2]])
                self.vector(r["paired"], delta)
                self.intervals(r, "paired", "ci")
                for field in ("miss", "token_ce", "segment_ce"):
                    self.assertEqual(r[field][0], a["rows"][key][field][0])
        gate = a["rows"]["en"]["paired"][1] <= -0.016 and a["rows"]["iv"]["paired"][0] < 0
        self.assertTrue(gate)
        self.assertEqual(a["extra_ok"], gate)

    def test_student_alignment(self):
        d = load("transfer107")
        self.assertTrue(d["unchanged"])
        self.assertEqual((d["materials"], d["parameters"], d["draws"]), (96, 44040192, 8000))
        self.assertEqual(d["keys"], ["label", "half", "dual"])
        e, z = (d["groups"][k] for k in ("en", "zh"))
        for r, left, right, seed in [(e, 512, 1024, 107081), (z, 77, 153, 107082)]:
            self.assertEqual((r["source"], r["accounts"], r["seed"]), (left, right, seed))
            m, ce = r["means"], r["ce"]
            self.assertTrue(all(-1 <= x <= 1 for x in r["fit_cos"]))
            a = (m[0] + m[1]) / sqrt(2 + 2 * r["fit_cos"][0])
            b = (m[0] + m[2]) / sqrt(2 + 2 * r["fit_cos"][1])
            self.vector(m[3:], [m[1]-m[2], m[1]-m[0], ce[1]-ce[0], ce[2]-ce[0],
                                a, b, a-m[0], a-b])
            self.intervals(r, "means", "ci")
            self.assertTrue(all(0 <= x + y <= right for x, y in zip(r["positive"], r["negative"])))
        initial = (all(e["ci"][i][0] > 0 for i in (0, 1, 3)) and z["means"][1] > 0
                   and max(r["means"][5] for r in (e, z)) <= 0)
        extended = z["ci"][0][0] > 0 and all(e["ci"][i][0] > 0 for i in (9, 10))
        self.assertEqual(d["passed"], initial and extended)
        self.assertTrue(initial)
        self.assertFalse(extended)
        self.assertLessEqual(e["ci"][9][0], 0)
        self.assertGreater(e["ci"][10][0], 0)

    def endpoints(self, study, seeds):
        d = load("source106" + study)
        self.assertEqual(d["seeds"], seeds)
        self.assertEqual(d["order"], ["base", "mask1", "control1", "mask2", "control2"])
        self.assertEqual((d["seed"], d["draws"]), (107031, 8000))
        for key, expected in SIZES.items():
            row = d["rows"][key]
            self.assertEqual(tuple(row[k] for k in ("n", "accounts", "tokens", "units")), expected)
            origin = load("sources107")["activation"]["rows"][key]
            self.assertEqual(row["forced_miss"][0], origin["miss"][0])
            self.assertAlmostEqual(row["segment_ce"][0], origin["segment_ce"][0], places=11)
            vals = [row["models"][k] for k in d["order"]]
            for a in vals:
                self.assertTrue(0 <= a["caps"] <= row["n"])
                self.assertTrue(0 <= a["exact"] <= row["n"])
            for name, points, interval, values in (
                ("edits", "delta", "ci", [100 * a["edits"] / row["units"] for a in vals]),
                ("ce", "paired", "paired_ci", row["segment_ce"]),
            ):
                x = [values[1] - values[2], values[3] - values[4]]
                self.vector(row[points], x + [sum(x) / 2])
                self.intervals(row, points, interval)
                history = row["relative"][name]
                y = [t - values[0] for t in values[1:]]
                self.vector(history["delta"], y + [sum(y[::2]) / 2, sum(y[1::2]) / 2])
                self.intervals(history, "delta", "ci")
        for rows in d["by_source"].values():
            self.assertEqual(len(rows), 5)
            for a in rows:
                self.assertTrue(0 <= a["left"] + a["right"] <= a["total"])
                self.assertTrue(abs(a["mean_signed"]) <= a["mean_abs"] <= 0.5)
                self.assertEqual(a["step_percentiles"], sorted(a["step_percentiles"]))

    def test_short_transfer(self):
        self.endpoints("b", [101091, 101093])

    def test_long_transfer(self):
        self.endpoints("c", [106091, 964137])
