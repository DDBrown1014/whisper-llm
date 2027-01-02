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
