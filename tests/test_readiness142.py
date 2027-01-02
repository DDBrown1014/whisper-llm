from pathlib import Path
from unittest import TestCase
import json

from tools.readiness142 import bottleneck, comparison

ROOT = Path(__file__).resolve().parents[1]


class Demo142(TestCase):
    def test_schedule(self):
        v = json.loads((ROOT / "results/preview142.json").read_text(encoding="utf-8"))
        self.assertEqual((v["model"], v["asr_projection_count"], v["pcm_checked"]), ("143", 96, 24))
        self.assertEqual(v["scope_combinations"], 12 * 2 * 3)
        self.assertEqual(v["tests"], 6 * v["scope_combinations"])
        self.assertEqual(v["displayed"], v["tests"])
        self.assertEqual(v["decisions_matched"], v["tests"])
        self.assertEqual(v["unchanged"] + len(v["changed"]), v["files"])
        self.assertFalse(any(v[k] for k in ("mic", "speaker", "board", "fpga", "extra_keys")))
        self.assertEqual(v["same_generation"], 10)

    def test_compact(self):
        a, b = [json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))
                for name in ("preview142.json", "compact142.json")]
        for k in ("tests", "decisions_matched", "extra_keys", "tokens", "same_generation",
                  "negative", "invalid", "guarded", "clarification", "displayed", "changed"):
            self.assertEqual(a[k], b[k])
        self.assertEqual(set(b["menu"]), {"tw", "en"})
        for k, result in b["menu"].items():
            self.assertEqual(result["cases"], 12 * 11 * 10)
            self.assertEqual(result["scope_items"], 34)
            self.assertLessEqual(result["max_width"], 80)
            for metric in (1, 2):
                self.assertLess(result["compact"][metric], result["preview"][metric])
                self.assertLessEqual(result["compact"][metric], result["old"][metric])
            self.assertGreater(result["added"][2], 0)

    def test_transition(self):
        r = comparison()
        for lang, stages in [("tw", [39, 39, 5, 5]), ("en", [37, 36, 7, 8])]:
            row = r[lang]
            self.assertEqual([row[x] for x in ("matching", "available", "need_new_matches", "need_new_eligible")], stages)
            self.assertEqual([row[x] for x in ("correct", "n", "equivalent_goal", "needed_correct")], [35, 48, 44, 9])
            self.assertEqual([row[x] for x in ("unsupported", "missing", "equivalent_cap", "need_blocked")], [11, 72, 2, 9])
            self.assertLess(100 * (row["equivalent_goal"] - 1), 90 * row["n"])
            self.assertGreater(100 * (row["equivalent_cap"] + 1), 4 * row["missing"])

    def test_invalid_counts(self):
        base = dict(correct=dict(n=10, counts=[9]), unsupported=dict(n=25, counts=[1]), matched=[9], eligible=[9])
        self.assertEqual(bottleneck(base)["need_blocked"], 0)
        self.assertEqual(bottleneck(base)["need_new_matches"], 0)
        for extra in (dict(matched=[8]), dict(eligible=[10]), dict(eligible=[True]), dict(unsupported=dict(n=0, counts=[0]))):
            with self.assertRaises(ValueError):
                bottleneck({**base, **extra})
