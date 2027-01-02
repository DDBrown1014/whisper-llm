import json
from pathlib import Path
import unittest


class SourceCounts(unittest.TestCase):
    def test_mixed_scripts(self):
        p = Path(__file__).resolve().parents[1] / "results" / "source125.json"
        data = json.loads(p.read_text(encoding="utf8"))
        self.assertEqual(data["protocol"], 8303569061)
        self.assertEqual(data["train_bytes"], 225143191 + 221426281)
        self.assertEqual(data["repo"], "ivanzhu109/zh-taiwan")
        s = data["stats"]
        self.assertEqual(s["all"], 2698)
        self.assertEqual(s["any_ascii_letter"], s["all"])
        self.assertEqual(s["has_mandarin_and_latin"], s["all"])
        self.assertTrue(0 <= s["questions"] <= s["all"])
        self.assertTrue(0 <= s["1_to_10s"] <= s["mono16000"] == s["all"])
        f = data["funnel"]
        keys = ("han_only", "length", "traditional", "sound", "novel", "unique", "unique_question")
        self.assertEqual(set(f), set(keys))
        left = s["all"] - s["any_ascii_letter"]
        for k in keys:
            self.assertTrue(0 <= f[k] <= left)
            left = f[k]
        self.assertEqual(data["eligible_count"], f["unique"] >= 512 and f["unique_question"] >= 64)
        self.assertTrue(f["unique"] <= data["valid_seconds"] <= f["unique"] * 10)
        self.assertFalse(data["eligible_count"])
