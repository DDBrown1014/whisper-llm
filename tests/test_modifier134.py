import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.modifier134 import inspect
from tools.audit_modifier134 import groups, evaluate
from tools.audit134 import TOPICS


class Modifier(unittest.TestCase):
    def test_location_implied(self):
        for lang, q, allowed, detail in [
            ("tw", "它有多高？", "height", None),
            ("tw", "它的高度排第幾？", "height", "comparison"),
            ("tw", "附近最近的車站呢？", "district", "place"),
            ("tw", "那裡的河是哪一條？", "river", None),
            ("en", "How many floors are above ground?", "above_floors", None),
            ("en", "What year was it founded?", "founding_year", None),
            ("en", "What month was it founded?", "founding_year", "time"),
            ("en", "Which river runs through here?", "river", None),
            ("en", "How fast does that river flow?", "river", "place"),
            ("en", "Who manages the landmark?", "landmark", "detail"),
        ]:
            with self.subTest(question=q):
                self.assertEqual(inspect(q, lang, {allowed}), (False, detail))

    def test_ablation(self):
        self.assertTrue(inspect("What is the height?", "en", {"city"})[0])
        self.assertFalse(inspect("What is the height?", "en", {"height"})[0])
        for q in ("", " "):
            with self.assertRaises(ValueError):
                inspect(q, "en", {"river"})

    def test_pairing(self):
        rows = []
        for lang in ("tw", "en"):
            for t in TOPICS:
                for j in range(1, 6):
                    for ok in (False, True):
                        q = ("請說明" if ok else "門票？") if lang == "tw" else ("Tell me" if ok else "Ticket?")
                        rows.append(dict(lang=lang, pair=j, id=len(rows)+1, topic=t, question=q, supported=ok))
        a = evaluate(rows)
        self.assertTrue(a["eligible"])
        self.assertEqual(a, evaluate(rows[::-1]))
        self.assertEqual(a["groups"]["en"]["form"]["implicit"]["combined"]["pairs_correct"], 6)
        self.assertEqual(a["groups"]["tw"]["all"]["allow"]["unsupported"], 30)
        rows[2]["supported"] = True
        with self.assertRaises(ValueError):
            groups(rows)
