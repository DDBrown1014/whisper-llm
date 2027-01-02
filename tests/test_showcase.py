import unittest
from tools.showcase import limits, summarize


def fixture():
    rows = []
    for lang in ("zh-TW", "en"):
        for j in range(150):
            ok = j % 3 != 2
            rows.append(dict(language=lang, speaker=j // 6 + 1, case=j + 1,
                             room="noise" if j % 6 >= 3 else "quiet",
                             answerable=ok, reply="answer" if ok else "clarify",
                             correct=ok, same=True, first_ms=4000 if ok else None))
    return rows


class TestProposal(unittest.TestCase):
    def test_integer_cutoffs(self):
        self.assertEqual(limits(1960, 1616), dict(engineering=[392, 290], challenge=[352, 258]))
        self.assertEqual(limits(2548, 1888), dict(engineering=[509, 339], challenge=[458, 302]))
        for x in (0, -3, 2.5, True):
            with self.assertRaises(ValueError):
                limits(5, x)

    def test_exact_boundaries(self):
        rows = fixture()
        for i in range(10):
            rows[3 * i]["correct"] = False
        for i in range(5):
            rows[3 * i]["first_ms"] = 4001
        rows[3]["same"] = False
        for i in [2, 5]:
            rows[i].update(reply="answer", first_ms=200)
        a = summarize(rows, draws=173)
        self.assertTrue(a["proposed_checks_met"])
        self.assertEqual(a, summarize(reversed(rows), draws=173))
        self.assertEqual(a["languages"]["zh-TW"]["all"]["p95_ms"], 4000)
        self.assertEqual(a["languages"]["en"]["ci95_pct"]["correct_pct"], [100., 100.])
        rows[8].update(reply="answer", first_ms=500)
        rows[31].update(correct=False, same=False, first_ms=4010)
        data = summarize(rows, draws=47)
        self.assertFalse(data["proposed_checks_met"])
        self.assertFalse(any(data["languages"]["zh-TW"]["checks"].values()))
        self.assertTrue(all(data["languages"]["en"]["checks"].values()))

    def test_timeout_remains_in_denominator(self):
        rows = fixture()
        for i in range(6):
            rows[3 * i].update(reply="none", first_ms=None, same=False, correct=False)
        rows[2].update(reply="none", same=False)
        rows[4].update(reply="clarify", first_ms=None, correct=False)
        a = summarize(rows, draws=64)["languages"]["zh-TW"]
        self.assertEqual(a["all"]["same"], 93)
        self.assertEqual(a["all"]["silent_missing"], 1)
        self.assertEqual(a["all"]["no_answer"], 7)
        self.assertIsNone(a["all"]["p95_ms"])
        self.assertFalse(a["checks"]["timing"])

    def test_malformed_rows(self):
        for diff in (dict(first_ms=0.5), dict(first_ms=-1), dict(first_ms=15001),
                     dict(room="noise"), dict(reply="none"), dict(speaker=True),
                     dict(correct=1), dict(case=2), dict(unknown="extra")):
            rows = fixture()
            rows[0].update(diff)
            with self.assertRaises(ValueError):
                summarize(rows, draws=4)
        rows = fixture()
        for r in rows:
            r["speaker"] = 1
        with self.assertRaises(ValueError):
            summarize(rows, draws=4)
        with self.assertRaises(ValueError):
            summarize(fixture()[1:], draws=4)

    def test_clarification_language_counts_separately(self):
        rows = fixture()
        for i in [2, 5]:
            rows[i].update(same=False)
        a = summarize(rows, draws=32)["languages"]["zh-TW"]
        self.assertEqual(a["all"]["all_same"], 148)
        self.assertTrue(a["checks"]["same"])
        self.assertFalse(a["checks"]["all_same"])
        self.assertLess(a["ci95_pct"]["all_same_pct"][0], 100)

    def test_speaker_pairs_retained(self):
        rows = fixture()
        for r in rows:
            if r["speaker"] == 2:
                r.update(reply="none", first_ms=None, same=False, correct=False)
        a = summarize(rows, draws=217)["languages"]["zh-TW"]
        self.assertEqual(a["all"]["all_same"], 144)
        for k in ("same_language_pct", "all_same_pct", "missing_clarified_pct", "within_4s_pct"):
            self.assertEqual(a["ci95_pct"]["correct_pct"], a["ci95_pct"][k])
