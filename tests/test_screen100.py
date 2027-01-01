"""Recompute counts and comparisons. Aggregate files do not contain bootstrap rows."""
from pathlib import Path
import json
import statistics
import unittest

D = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


class ScreeningTests(unittest.TestCase):
    def test_paired_outcomes(self):
        for key, n, removed in [("student", 2048, 24), ("decoder", 896, 9)]:
            x = read("screen100.json")[key]
            self.assertEqual((x["seed"], x["draws"], x["accounts"]), (970120, 8000, n))
            baseline, *rest = x["models"]
            controls = rest[::2] if key == "student" else [baseline, baseline]
            candidates = rest[1::2] if key == "student" else rest
            self.assertEqual(x["near_removed"], removed)
            for part, size in (("full", n), ("filtered", n-removed)):
                block = x[part]
                self.assertEqual(block["accounts"], size)
                a, b = [block["counts"][mode] for mode in x["conditions"]]
                denom = a[baseline]["words"]
                self.assertGreater(denom, 0)
                for t in (a, b):
                    self.assertEqual(set(t), set(x["models"]))
                    for row in t.values():
                        self.assertEqual(row["words"], denom)
                        self.assertAlmostEqual(100 * row["errors"] / denom, row["wer_pct"])
                        self.assertTrue(all(0 <= row[k] <= size for k in ("exact", "lid_errors", "capped")))
                diff = [sum(t[j]["errors"]-t[i]["errors"] for t in (a, b))
                        for i, j in zip(controls, candidates)]
                env = [sum(t[j]["errors"]-t[baseline]["errors"] for j in candidates) for t in (a, b)]
                self.assertEqual(block["seed_edit_deltas"], diff)
                self.assertEqual(block["condition_edit_deltas_vs_parent"], env)
                self.assertAlmostEqual(block["paired_pp"], 100*sum(diff)/(4*denom))
                lo, hi = block["ci95_pp"]
                self.assertLessEqual(lo, hi)
                checks = dict(paired_upper_negative=hi < 0, both_seeds_lower=max(diff) < 0,
                              conditions_vs_parent=max(env) <= 0)
                if key == "decoder":
                    checks["lid_identical"] = all(t[j]["lid_errors"] == t[baseline]["lid_errors"]
                                                   for t in (a, b) for j in candidates)
                    checks["caps_no_increase"] = all(t[j]["capped"] <= t[baseline]["capped"]
                                                      for t in (a, b) for j in candidates)
                self.assertEqual(block["checks"], checks)
                self.assertEqual(block["passed"], all(checks.values()))
            self.assertEqual(x["passed"], x["full"]["passed"] and x["filtered"]["passed"])
            self.assertFalse(x["passed"])

    def test_account_history_is_descriptive(self):
        d = read("screen100.json")["decoder"]
        sub = list(d["previous_cv_draws"].values())
        self.assertEqual(sorted(t["accounts"] for t in sub), [294, 602])
        for m, counts in d["full"]["counts"].items():
            for k, row in counts.items():
                for metric in ("words", "errors", "capped", "lid_errors", "exact"):
                    self.assertEqual(sum(t["counts"][m][k][metric] for t in sub), row[metric])

    def test_forced_english(self):
        d = read("screen100.json")["forced"]
        for v in d.values():
            self.assertEqual(sum(v["improved_same_worse"]), v["wrong"])
            self.assertAlmostEqual(100*(v["errors_forced"]-v["errors_before"])/v["words"], v["net_pp"])
            self.assertLess(v["affected_words"], v["words"])
        self.assertLess(-d["difficult"]["net_pp"], .5)
        self.assertEqual(d["difficult"]["improved_same_worse"], [18, 9, 10])

    def test_clips_inside_the_decoder(self):
        d = read("screen100.json")["activation"]
        r = d["rows"]
        self.assertEqual(len(set(x[0] for x in r)), 60)
        self.assertEqual(len(r), 60)
        self.assertTrue(all(x[0].startswith("model.decoder.") and x[-1] > 0 for x in r))
        self.assertEqual(sum(x[-1] for x in r), 1238396928)
        for i, pair in enumerate([(7601779, 3724514), (7420374, 3542257), (7534772, 3638819)], 1):
            self.assertTrue(all(min(x[i]) >= 0 and sum(x[i]) <= x[-1] for x in r))
            self.assertEqual(tuple(map(sum, zip(*(x[i] for x in r)))), pair)

    def test_board_timings(self):
        d = read("board100.json")
        rows = d["measurements"]
        self.assertTrue(d["cleaned"])
        self.assertEqual((d["threads"], d["beam"], d["padding"], d["desktop_matches"]), (4, 4, 48, 6))
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["language"], r["mode"]) for r in rows},
                         {(l, m) for l in ("en", "zh-TW") for m in ("single", "dual", "grouped")})
        for r in rows:
            self.assertEqual(len(r["times"]), 5)
            self.assertEqual(r["second"], r["language"] == "en" and r["mode"] != "single")
            for front, extra, decode, total in r["times"]:
                self.assertAlmostEqual(front+extra+decode, total)
                self.assertEqual(extra > 0, r["second"])
            duration = statistics.median(t[-1] for t in r["times"])
            self.assertAlmostEqual(duration, r["median"])
            self.assertAlmostEqual(duration/r["audio"], r["rtf"])


if __name__ == "__main__":
    unittest.main()
