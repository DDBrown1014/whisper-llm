"""141A uses aggregate data and made-up questions. No private weights needed."""
from pathlib import Path
from unittest import TestCase
import hashlib
import json
import math
from tools.audit_modifier134 import TOPICS, DIGEST
from tools import semantic141 as sm

ROOT = Path(__file__).resolve().parents[1]


def data(path):
    return json.loads((ROOT / "results" / path).read_text(encoding="utf-8"))


class Audit141(TestCase):
    def test_archive(self):
        entry = data("semantics141.json")
        self.assertEqual(entry["panel_sha"], DIGEST)
        # Reconstitute the original literal before the lexical comparator was added.
        core = (ROOT / "tools" / "semantic141.py").read_text(encoding="utf-8").split("def grams(")[0]
        core = core.replace(':" + "\\n"', ':\\n"').rstrip() + '\n'
        self.assertEqual(hashlib.sha256(core.encode()).hexdigest(), entry["source"])
        self.assertEqual((entry["control"]["calls"], entry["challenge"]["calls"], entry["verified"]),
                         (2 * 36 * 2, 2 * 60 * 7, 24))
        for lang in ("tw", "en"):
            topics = entry["by_topic"][lang]
            self.assertEqual(set(topics), set(TOPICS))
            self.assertTrue(all(sum(r) == 5 for r in topics.values()))
            a = entry["stats"][lang]
            self.assertEqual([sum(col) for col in zip(*topics.values())], [a["wins"], a["ties"], a["losses"]])
            b = entry["lexical"][lang]
            self.assertEqual(b["wins"] + b["ties"] + b["losses"], 30)
            self.assertFalse(a["passes"])
            self.assertLess(a["wins"], b["wins"])
        self.assertFalse(entry["passed"])
        self.assertFalse(sm.comparison_passes(entry["stats"], entry["lexical"]))

    def test_questions(self):
        for site_tw, site_en, keys in TOPICS.values():
            for name, lang in [(site_tw, "tw"), (site_en, "en")]:
                bag = sm.references(name, keys, lang)
                self.assertEqual(len(set(bag)), 6)
                self.assertTrue(all(name in t and sm.prefix(t, lang).endswith("\n") for t in bag))
        with self.assertRaises(ValueError):
            sm.references("A", "height height district", "tw")
        self.assertEqual(sm.prefix("x", "en"), "Original: x\nAnother way to ask:" + "\n")

    def test_probabilities(self):
        self.assertAlmostEqual(sm.alignment([[1000, 1000], [-1000, -1000]], [0, 1]), -math.log(2))
        self.assertAlmostEqual(sm.relative(-2.5, [-1, -4, -3, -2, -1.5, -3]), 1.5)
        for rows, ids in [([[0]], [1]), ([[math.inf]], [0]), ([[0]], [-1]), ([[0]], [0.5]), ([], [])]:
            with self.assertRaises(ValueError):
                sm.alignment(rows, ids)
        for bad in [[-1] * 7, [-1] * 5 + [math.nan], [-1] * 5 + [.1]]:
            with self.assertRaises(ValueError):
                sm.relative(-3, bad)

    def test_stopping_rule(self):
        good = [(2, 1)] * 27 + [(1, 1)] * 3
        on_edge = [1] * 30 + [0] * 6
        ok = sm.evaluate(good, on_edge)
        self.assertTrue(ok["passes"])
        self.assertFalse(sm.evaluate(good, on_edge[1:] + [0])["passes"])
        self.assertFalse(sm.evaluate(good[1:] + [(0, 0)], on_edge)["passes"])
        model = dict.fromkeys(("tw", "en"), ok)
        self.assertTrue(sm.comparison_passes(model, {"tw": {"wins": 27}, "en": {"wins": 26}}))
        self.assertFalse(sm.comparison_passes(model, {"tw": {"wins": 26}, "en": {"wins": 27}}))
        with self.assertRaises(ValueError):
            sm.evaluate(good[1:], on_edge)

    def test_dice(self):
        self.assertEqual(sm.grams("Ｔower A? Where?", "tower a", "en"), {("where",)})
        self.assertEqual(sm.grams("台塔多高？", "臺塔", "tw"), {("多",), ("高",), ("多", "高")})
        self.assertEqual(sm.dice(set(), set()), 0)
        self.assertAlmostEqual(sm.dice({1, 2, 3}, {1, 2}), 4 / 5)
        panel = []
        for idx, lang in enumerate(("tw", "en")):
            for row in TOPICS:
                site = TOPICS[row][idx]
                ref = sm.references(site, TOPICS[row][2], lang)[0]
                for i in range(5):
                    for pos in (True, False):
                        panel.append(dict(id=len(panel)+1, lang=lang, pair=i+1, topic=row, supported=pos,
                                          question=ref if pos else site + " 2345"))
        for counts in sm.lexical(panel).values():
            self.assertEqual((counts["wins"], counts["oracle_false"]), (30, 0))

    def test_coverage_140(self):
        for row in data("allocation140.json").values():
            self.assertEqual(len(row["span"]), 25)
            values = [v for pair in row["span"] for v in pair]
            self.assertEqual((len(values), sum(values)), (50, 20000))
            self.assertEqual((min(values), max(values)), (row["min"], row["max"]))
            self.assertGreater(row["min"], 0)
            self.assertEqual([sum(column) for column in zip(*row["span"])], [10000] * 2)
