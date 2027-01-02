"""Check locked sampling totals, source-day clustering, and nested comparison counts."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((ROOT / "diagnostic115.json").read_text(encoding="utf-8"))


class DiagnosticSampling(unittest.TestCase):
    def test_accounting(self):
        self.assertFalse(DATA["selection_allowed"])
        self.assertEqual(DATA["model_usage"], "none")
        self.assertEqual(DATA["retained"], sum(r["count"] for r in DATA["sampling"].values()))
        for k, r in DATA["sampling"].items():
            s = r["stats"]
            self.assertEqual((r["models"], r["goal"], r["count"]), (0, 2048, 2048))
            self.assertEqual(s["verified"], 103 if k == "tw" else 6)
            self.assertEqual(s["rows"], 103000 if k == "tw" else 73410)
            self.assertEqual(s["eligible"], sum(r["checked"].values()))
            self.assertEqual(r["checked"]["ok"] + r["checked"].get("audio_invalid", 0), s["eligible"])
            self.assertEqual(s["unique_text"], s["eligible"])
            self.assertGreaterEqual(r["checked"]["ok"], r["count"])
            rejected = s["qualified"] - s["eligible"]
            overlap = sum(s[x] for x in ["prior_group", "prior_segment", "prior_text"]) - rejected
            self.assertEqual(overlap, 0 if k == "tw" else 12)
            self.assertEqual(s["qualified"] - s["prior_group"] - s["eligible"], 3 if k == "tw" else 2)
            histogram = r["multiplicity"]
            self.assertEqual(sum(histogram.values()), r["groups"])
            self.assertEqual(sum(int(x)*n for x, n in histogram.items()), r["count"])
            self.assertLessEqual(max(map(int, histogram)), 3 if k == "tw" else 1)
            self.assertEqual(r["duration"], sorted(r["duration"]))
            self.assertTrue(r["duration"][0] <= r["seconds"]/r["count"] <= r["duration"][-1])

    def test_parliament_selection_bias(self):
        a = DATA["sampling"]["tw"]
        s = a["stats"]
        self.assertEqual([s[k] for k in ("before_cer", "after_cer", "after_length", "qualified")],
                         [32808, 20645, 16391, 6892])
        self.assertEqual(a["under5"], 0)
        self.assertEqual(a["atleast10"], a["count"])
        self.assertEqual(a["groups"], 1987)
        self.assertEqual(a["multiplicity"], {"1": 1926, "2": 61})

    def test_calendar_scope(self):
        t = DATA["calendar"]
        self.assertEqual(t["selected_urls"], DATA["sampling"]["tw"]["groups"])
        self.assertEqual(t["missing"] + t["selected_urls_with_several_dates"], 0)
        self.assertEqual(t["dates"], 131)
        self.assertLess(t["dates"], t["selected_urls"])
        self.assertLessEqual(t["effective_if_clustered"], t["dates"])
        stages = DATA["by_prior"]["results"]
        for key in ["rows", "days", "common", "overlap"]:
            xs = [stages[n][key] for n in ("first", "eligible", "all")]
            self.assertEqual(xs, sorted(xs))
        self.assertEqual(stages["eligible"]["rows"], 11154)
        self.assertEqual(stages["all"]["rows"], 14764)
        self.assertEqual(2048 - stages["all"]["overlap"], 73)
        self.assertEqual(t["dates"] - stages["all"]["common"], 15)
        self.assertLessEqual(t["shared_rows_at_least"], stages["all"]["overlap"])

    def test_near_sentences(self):
        d = DATA["near_train"]
        for stage, n in [("original", 194734), ("extended", 235707)]:
            self.assertEqual(sum(v["rows"] for v in d[stage].values()), n)
            for lang, m in d[stage].items():
                self.assertEqual((m["n"], m["exact"]), (2048, 0))
                self.assertLessEqual(m["three_fourths"], m["half"])
                self.assertLessEqual(m["half"], m["n"])
                for field in ["near", "half", "three_fourths"]:
                    self.assertLessEqual(m[field], d["extended"][lang][field])
        self.assertEqual([d[key]["en"]["near"] for key in ("original", "extended")], [24, 37])
        self.assertEqual(d["extended"]["tw"]["near"], 0)

    def test_surplus(self):
        more = json.loads((ROOT / "remaining115.json").read_text(encoding="utf-8"))
        for k, rec in more.items():
            sample = DATA["sampling"][k]
            self.assertEqual(rec["reproduced"], sample["count"])
            self.assertEqual(rec["qualified"], sample["checked"]["ok"])
            self.assertEqual(rec["remaining"], rec["kept"])
            remaining = rec["kept"]
            self.assertEqual(remaining["n"], rec["qualified"] - rec["reproduced"])
            self.assertEqual(remaining["n"], rec["clear_from_selected"])
            self.assertEqual(remaining["n"], remaining["units_by_audio_id"])
            self.assertEqual(remaining["n"], remaining["normalized"])
            self.assertEqual(sum(rec["clashes"].values()), 0)
            self.assertEqual(remaining["novel_groups"], sample["groups_valid"] - sample["groups"])
            self.assertLessEqual(remaining["novel_groups"], remaining["novel_group_rows"])
            self.assertLessEqual(remaining["novel_group_rows"], remaining["n"])
        tw, en = more["tw"]["kept"], more["en"]["kept"]
        self.assertEqual([tw[k] for k in ("new_days", "missing_day", "novel_groups", "rows_other_day")], [0] * 4)
        self.assertEqual([tw["n"], tw["groups"], tw["distinct_days"]], [4698, 1320, 125])
        self.assertEqual([en["n"], en["groups"], en["novel_groups"], en["novel_group_rows"]], [524, 465, 193, 222])
        self.assertEqual(en["groups"] - en["novel_groups"], 272)
        self.assertEqual(en["n"] - en["novel_group_rows"], 302)
