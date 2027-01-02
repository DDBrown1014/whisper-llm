"""Recompute the public end-point controls and the two distinct 123A decisions."""
import json
import unittest
from pathlib import Path


def get(name):
    return json.loads((Path(__file__).resolve().parents[1] / "results" / (name + ".json")).read_text(encoding="utf8"))


class DoubleBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = get("count123")
        cls.stats = get("stability123")

    def test_schedule_and_exposure(self):
        for name, x in self.counts.items():
            self.assertIn(name, self.stats["models"])
            self.assertEqual((x["updates"], x["microbatches"], x["visits"]), (12288, 24576, 294912))
            self.assertEqual((x["verified"], x["history_checked"], x["unchanged_schedule"]), (675840, 6, 6))
            self.assertTrue(x["numeric_checks"] and x["one_endpoint"] and x["first_half_comparable"])
            runs = x["draws_by_block"]
            self.assertEqual(len(runs), 12)
            self.assertEqual(runs[5]["seen"], x["control_seen"])
            self.assertEqual(runs[5]["draws"], x["original_draws"])
            self.assertEqual(runs[-1]["seen"], x["unique"])
            self.assertEqual(sum(x["unique"].values()), 128714)
            self.assertEqual(sum(x["counts"].values()), x["draws_including_joins"])
            for i, row in enumerate(runs, 1):
                self.assertEqual((row["step"], row["update"]), (2048 * i, 1024 * i))
                hist = row["histogram"]
                self.assertEqual(sum(hist.values()), 11154)
                self.assertEqual(sum(int(k) * v for k, v in hist.items()), row["iv"])
                self.assertEqual(11154 - hist.get("0", 0), row["distinct_iv"])
            self.assertEqual(runs[-1]["histogram"], {"1": 4549, "2": 6605})
            self.assertEqual(x["clipped"], [12288, 0])
            self.assertEqual(x["exceed"], sorted(x["exceed"], reverse=True))
            self.assertEqual(len(x["quantiles"]), 7)
            for col in zip(*x["quantiles"]):
                self.assertEqual(sorted(col), list(col))

    def test_weighted_rates(self):
        self.assertEqual(self.stats["units"], [2221, 3090, 1232])
        for name, item in self.stats["models"].items():
            rows = item["rows"]
            self.assertEqual([v["seed"] for v in rows], [0, 119011, 119012, 119013, 119014, 119015])
            for v in rows:
                score = sum(w*a/b for w,a,b in zip((50,25,25), v["edits"], self.stats["units"]))
                self.assertAlmostEqual(score, v["score"], places=10)
            self.assertAlmostEqual(item["mean"], sum(x["score"] for x in rows[1:])/5, places=10)
        for k, t in self.stats["comparisons"].items():
            for path in ("raw", "repeated"):
                def mean(field):
                    rows = [self.stats["models"][key] for key in t[field]]
                    scores = [j["rows"][0]["score"] if path == "raw" else j["mean"] for j in rows]
                    return sum(scores)/len(rows)
                self.assertAlmostEqual(mean("candidate") - mean("control"), t[path]["delta_pp"][-1], places=10)
                self.assertEqual(t[path]["clips"], 563)

    def test_method_and_candidate_are_distinct(self):
        z = self.stats
        c = z["comparisons"]
        out = z["advance"]
        seeds = ["seed106091", "seed964137"]
        for field, label in (("raw", "raw_both"), ("repeated", "average_both")):
            self.assertEqual(out[label], all(c[k][field]["delta_pp"][-1] < 0 for k in seeds))
        self.assertEqual(out["method"], out["average_both"] and c["joint"]["repeated"]["ci95_pp"][-1][1] < 0)
        baseline = z["models"]["othercv143"]
        candidate = z["models"]["doubleb229"]
        ref = baseline["rows"][0]["edits"]
        v = candidate["rows"][0]
        self.assertEqual(ref, [341, 419, 235])
        raw = (all(a <= b for a,b in zip(v["edits"], ref)) and v["edits"] != ref
               and v["wrong"] <= 1 and v["caps"] == 0)
        rep = candidate["mean"] < min(baseline["mean"], z["models"]["mask212"]["mean"])
        self.assertEqual(out["matched_raw"], raw)
        self.assertEqual(out["candidate_repeated"], rep)
        self.assertEqual(out["noise_check"], raw and rep and out["raw_both"])
