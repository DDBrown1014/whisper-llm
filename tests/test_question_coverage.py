"""Only synthetic references and published aggregate counts are used here."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from question_coverage import COLUMNS, coverage, flags


class QuestionCoverage(unittest.TestCase):
    def test_boundary_and_width(self):
        rows = [(" 怎 麼 走？ ", 0.5, "x"), ("怎麼走?", 6.0, "y"), ("怎麼走？", 6.01, "y")]
        result = coverage(rows, "zh-TW")
        self.assertEqual(result["strict"], [2, 2, 1])
        self.assertEqual(result["end"], [3, 2, 1])
        self.assertFalse(flags(" Can it swim? ", .49, "en")[7])
        self.assertTrue(flags(" Can it swim? ", .5, "en")[7])

    def test_length_and_lexicon_do_not_imply_intent(self):
        rows = [("What are flowers? I forgot.", 3, "a"), ("wholesale?", 4, "b"),
                ("Which ones", 3, "c"), ("how about these?", 4, "c")]
        result = coverage(rows, "en")
        self.assertEqual(result["strict"], [1, 1, 1])
        self.assertEqual(result["cue"], [3, 2, 3])
        self.assertEqual(result["mark"], [3, 3, 3])
        self.assertEqual(result["end"], [2, 2, 2])
        self.assertEqual(coverage([("買嗎？明天再說。", 10, "x")], "zh-TW")["end"], [0, 0, 0])

    def test_bad_inputs(self):
        for args in [([("ok", 0, "x")], "en"), ([("ok", float("nan"), "x")], "en"),
                     ([("ok", True, "x")], "en"), ([(" ", 1, "x")], "en"),
                     ([("ok", 3, None)], "en"), ([], "xx")]:
            with self.assertRaises(ValueError):
                coverage(*args)

    def test_counts_and_intersections(self):
        data = json.loads((ROOT / "results" / "questions110.json").read_text(encoding="utf8"))
        self.assertEqual(tuple(data["columns"]), COLUMNS)
        groups = data["groups"]
        self.assertEqual(groups["tw"]["strict"], [458, 112, 135])
        self.assertEqual(groups["iv"]["short"], [0, 0, 0])
        self.assertEqual(groups["cv"]["strict"], [140, 130, 140])
        chain = ["extra", "outside_train", "outside_trial", "outside_screens",
                 "outside_students", "outside_pool"]
        self.assertEqual([groups[k]["strict"][0] for k in chain], [192, 50, 21, 10, 1, 0])
        for g in groups.values():
            self.assertEqual(tuple(g), COLUMNS)
            for n, accounts, texts in g.values():
                self.assertTrue(0 <= accounts <= n and 0 <= texts <= n)
            for child, parents in (("strict", ["short_end", "short_cue", "end_cue"]),
                                   ("short_end", ["short", "end"]), ("short_cue", ["short", "cue"]),
                                   ("end_cue", ["end", "cue"]), ("end", ["mark"])):
                for parent in parents:
                    self.assertTrue(all(a <= b for a, b in zip(g[child], g[parent])))
        for first, second in zip(chain, chain[1:]):
            for col in COLUMNS:
                self.assertTrue(all(a >= b for a, b in zip(groups[first][col], groups[second][col])))

    def test_explicit_omissions(self):
        from question_coverage import unselected_probability
        from itertools import combinations, product
        # Three owned rows, two in the first cell and one in the second.
        samples = list(product(combinations(range(5), 3), combinations(range(4), 2)))
        hits = sum(0 in x and 1 in x and 0 in y for x, y in samples)
        self.assertAlmostEqual(unselected_probability([(5, 3, 2), (4, 2, 1)]), hits / len(samples))
        self.assertEqual(unselected_probability([(5, 1, 2)]), 0.0)
        self.assertEqual(unselected_probability([(1, 1, 1)]), 1.0)
        with self.assertRaises(ValueError):
            unselected_probability([(5, 1, 2), (5, 6, 1)])

    def test_length_matched_expectation(self):
        d = json.loads((ROOT / "results" / "matching110.json").read_text(encoding="utf8"))
        groups = json.loads((ROOT / "results" / "questions110.json").read_text(encoding="utf8"))["groups"]
        self.assertEqual(d["available"] - d["paired"], 3700)
        self.assertEqual((d["seed"], d["draws"]), (110055, 8000))
        self.assertEqual(d["start"], [groups["outside_train"][k][0] for k in d["columns"]])
        self.assertEqual(d["observed"][1], [groups["outside_trial"][k][0] for k in d["columns"]])
        lower, upper = d["simulated_quantiles"]
        for i in range(4):
            self.assertGreaterEqual(d["start"][i], d["observed"][0][i])
            self.assertGreaterEqual(d["observed"][0][i], d["observed"][1][i])
            for level in [0, 1]:
                self.assertLessEqual(lower[level][i], d["observed"][level][i])
                self.assertLessEqual(d["observed"][level][i], upper[level][i])
                se = d["simulated_sd"][level][i] / d["draws"] ** .5
                self.assertLess(abs(d["simulated_mean"][level][i] - d["expected"][level][i]), 4 * se)

    def test_known_coverage_limits(self):
        self.assertFalse(flags("Don't you agree?", 2, "en")[7])
        self.assertFalse(flags("How far?\"", 2, "en")[7])
        self.assertFalse(flags("何時到站？", 2, "zh-TW")[7])
        # A quotation or fragment may still pass all three checks.
        self.assertTrue(flags("他轉述她問的是什麼？", 2, "zh-TW")[7])
