import copy
import random
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.coverage134 import FIELDS, Request, parse, score
from tools.audit134 import TOPICS, evaluate, pairs


def artificial():
    rows = []
    for lang in ("en", "tw"):
        for topic, (tw, en, card) in TOPICS.items():
            name = en if lang == "en" else tw
            for n in range(1, 6):
                fields = card.split()[:1 if n < 4 else 2]
                for j in range(2):
                    names = fields if not j else fields[:-1] + ["hours"]
                    q = f"{name} {lang} {n} {j}"
                    rows.append(dict(id=len(rows)+1, lang=lang, topic=topic, pair=n,
                                     question=q, needs=names))
    return rows


class Phrases(unittest.TestCase):
    def test_english(self):
        cases = [
            ("How tall is Pilot?", "height"),
            ("What district and city is Pilot in?", "district city"),
            ("Who built Pilot and in which year did construction start?", "builder start_year"),
            ("What was Pilot's original name?", "predecessor"),
            ("What was Pilot used for?", "former_use"),
            ("What kind of rock did the river cut at Pilot?", "river rock"),
            ("Which city is Pilot in and how much is admission?", "city fee"),
            ("How many floors does Pilot have above and below ground?", "above_floors below_floors"),
            ("What are the opening hours at Pilot?", "hours"),
            ("How did Pilot form?", "formation"),
            ("What year was Pilot completed?", "completion_year"),
        ]
        for q, expected in cases:
            with self.subTest(q=q):
                self.assertEqual(parse(q, "en", "Pilot"), Request(frozenset(expected.split()), False))

    def test_taiwan(self):
        cases = [
            ("甲地在哪個縣市，以及哪個行政區？", "city district"),
            ("甲地有多高？地下共有幾層？", "height below_floors"),
            ("甲地的前身叫什麼？", "predecessor"),
            ("請問甲地的舊用途？", "former_use"),
            ("甲地什麼時候完工？", "completion_year"),
            ("是誰蓋了甲地？", "builder"),
            ("甲地是哪一年創立的？", "founding_year"),
            ("甲地哪年動工？", "start_year"),
            ("甲地的代表地標？", "landmark"),
            ("甲地的開放時間及門票呢？", "hours fee"),
            ("甲地的地址？", "address"),
        ]
        for q, expected in cases:
            with self.subTest(q=q):
                self.assertEqual(parse(q, "tw", "甲地"), Request(frozenset(expected.split()), False))

    def test_abstain_and_mask(self):
        for q, lang, name in [
            ("Where is Pilot?", "en", "Pilot"), ("Pilot and Pilot city", "en", "Pilot"),
            ("How tall is Copilot?", "en", "Pilot"), ("請問甲地的電話和高度？", "tw", "甲地"),
            ("Tell me about River District", "en", "River District"),
            ("What city is Pilot in and who designed it?", "en", "Pilot"),
            ("How tall is Pilot and which train do I take?", "en", "Pilot"),
        ]:
            self.assertLess(score(parse(q, lang, name), FIELDS), 1)

    def test_field_removal(self):
        r = parse("Pilot height and address", "en", "Pilot")
        self.assertEqual(score(r, {"height", "address"}), 1)
        self.assertEqual(score(r, {"height"}), -1)
        self.assertEqual(score(r, {"address"}), -1)
        self.assertEqual(score(r, {"height", "address", "builder"}), 1)
        with self.assertRaises(ValueError):
            score(r, {"typo"})

    def test_order_and_ties(self):
        rows = artificial()
        a = evaluate(rows)
        self.assertFalse(a["candidate"])
        random.Random(1).shuffle(rows)
        for i, r in enumerate(rows):
            r["id"] = i+1
            r["needs"].reverse()
        self.assertEqual(a, evaluate(rows))
        for r in a["languages"].values():
            s = r["all"]
            self.assertEqual(s["pairs"], 30)
            self.assertEqual(s["frontier"][-1]["unsupported"], 30)
            self.assertEqual(s["best_supported_at_4pct"], 0)
            self.assertEqual(s["required_deleted"], 0)
            self.assertEqual(s["uncertain_scores"], 60)

    def test_schema(self):
        valid = artificial()
        self.assertEqual(len(pairs(valid)), 60)
        for i, changes in [(0, {"pair": True}), (2, {"lang": "zh"}), (4, {"needs": ["hours"]}),
                           (7, {"needs": ["city", "fee"]}), (9, {"needs": ["height", "height"]}),
                           (5, {"gold": False}), (1, {"id": 1}), (2, {"question": "Where?"})]:
            rows = copy.deepcopy(valid)
            rows[i].update(changes)
            with self.assertRaises(ValueError):
                pairs(rows)
