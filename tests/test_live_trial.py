"""Only synthetic time stamps and judgments are used."""
import csv
import json
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from tools import live_trial as lt
from tools.showcase import LANG, summarize


def replace(path, change):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    change(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


class TestLiveTrial(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        self.batch = lt.create(self.root, seed=140021)
        self.plan = lt.schedule(140021)
        self.pos = [j for j, r in enumerate(self.plan) if r["answerable"] and r["language"] == "zh-TW"]
        self.neg = [j for j, r in enumerate(self.plan) if not r["answerable"] and r["language"] == "zh-TW"]

    def fill(self, modify=None):
        records = []
        for r in self.plan:
            answer = bool(r["answerable"])
            record = dict(language=r["language"], speaker=r["speaker"], room=r["room"],
                          case=r["case"], answerable=answer,
                          reply="answer" if answer else "clarify", same=True,
                          correct=answer, first_ms=3940 if answer else None)
            records.append(record)
        if modify is not None:
            modify(records)

        def verdicts(rows):
            for row, item in zip(rows, records):
                row.update(reply=item["reply"], same=int(item["same"]), correct_1=int(item["correct"]),
                           correct_2=int(item["correct"]) if row["parts"] == "2" else "")

        def times(rows):
            for row, item in zip(rows, records):
                if item["reply"] != "none":
                    first = item["first_ms"] if item["reply"] == "answer" else 1036
                    row.update(first_ms=first, end_ms=first + 950)
        replace(self.root / "time.csv", times)
        for panel in lt.PANELS:
            replace(self.root / (panel + ".csv"), verdicts)
        return records

    def test_schedule(self):
        self.assertEqual(len(self.plan), 300)
        self.assertNotEqual(lt.schedule(140022), self.plan)
        for seed in range(30):
            rows = lt.schedule(seed)
            for lang in LANG:
                part = [r for r in rows if r["language"] == lang]
                self.assertEqual(sorted(r["case"] for r in part), list(range(1, 151)))
                self.assertEqual([r["order"] for r in part], list(range(1, 151)))
                dual = [r for r in part if r["parts"] == 2]
                self.assertEqual(Counter(r["room"] for r in dual), {"quiet": 10, "noise": 10})
                self.assertEqual(len({r["speaker"] for r in dual}), 20)
                self.assertTrue(all(r["answerable"] for r in dual))
                for i in range(1, 26):
                    for room in lt.ROOMS:
                        self.assertEqual(sorted(r["answerable"] for r in part
                                               if r["speaker"] == i and r["room"] == room), [0, 1, 1])

    def test_blinding_and_no_overwrite(self):
        for name in ("order", "time", "judge_a", "judge_b"):
            first = (self.root / (name + ".csv")).read_text(encoding="utf-8-sig").splitlines()[0]
            for word in ("case", "answerable", "seed", "model") + (() if name in lt.PANELS else ("parts",)):
                self.assertNotIn(word, first)
        with self.assertRaises(FileExistsError):
            lt.create(self.root)
        with self.assertRaises(ValueError):
            lt.score(self.root)

    def test_boundaries_match_original(self):
        def adjust(rows):
            for i in self.pos[:10]:
                rows[i]["correct"] = False
            for i in self.pos[:5]:
                rows[i]["first_ms"] = 4001
            rows[self.pos[5]]["first_ms"] = 4000
            rows[self.pos[7]]["same"] = False
            for i in self.neg[:2]:
                rows[i].update(reply="answer", first_ms=2000)
        direct = summarize(self.fill(adjust))
        replace(self.root / "judge_b.csv", lambda rows: rows.reverse())
        report = lt.score(self.root)
        self.assertEqual(report["disagreements"], 0)
        self.assertTrue(report["proposed_checks_met"])
        for lang in LANG:
            result = report["languages"][lang].copy()
            detail = result.pop("detail")
            self.assertEqual(detail["two_part_total"], 20)
            self.assertEqual(result, direct["languages"][lang])
        self.assertEqual(report["languages"]["zh-TW"]["all"]["p95_ms"], 4000)
        self.assertEqual(report["languages"]["zh-TW"]["detail"]["p95_end_ms"], 4950)

    def test_no_reply_not_excluded(self):
        def adjust(rows):
            for i in self.pos[:6] + self.neg[:2]:
                rows[i].update(reply="none", same=False, correct=False, first_ms=None)
        self.fill(adjust)
        output = lt.score(self.root)
        result = output["languages"]["zh-TW"]
        self.assertFalse(output["proposed_checks_met"])
        self.assertEqual(result["all"]["no_answer"], 6)
        self.assertEqual(result["all"]["silent_missing"], 2)
        self.assertEqual(result["all"]["within"], 94)
        self.assertIsNone(result["all"]["p95_ms"])
        self.assertIsNone(result["detail"]["p95_end_ms"])

    def test_resolve(self):
        self.fill()
        i = next(j for j in self.pos if self.plan[j]["parts"] == 1)
        replace(self.root / "judge_b.csv", lambda rows: rows[i].update(correct_1=0))
        self.assertEqual(lt.score(self.root), {"needs_review": 1})
        third = self.root / "adjudicate.csv"
        self.assertEqual(len(lt._read(third, lt.JUDGE)), 1)
        self.assertFalse((self.root / "aggregate.json").exists())
        with self.assertRaises(ValueError):
            lt.score(self.root)
        replace(third, lambda rows: rows[0].update(reply="answer", same=1, correct_1=0))
        output = lt.score(self.root)
        self.assertEqual(output["disagreements"], 1)
        self.assertEqual(output["languages"]["zh-TW"]["all"]["correct"], 99)
        replace(third, lambda rows: rows[0].update(ticket="wrong"))
        with self.assertRaises(ValueError):
            lt.score(self.root)

    def test_unknown_or_modified_fields(self):
        self.fill()
        path = self.root / "time.csv"
        original = path.read_bytes()
        for operation in (lambda rows: rows.pop(), lambda rows: rows.append(rows[4]),
                          lambda rows: rows[0].update(batch="wrong"),
                          lambda rows: rows[0].update(first_ms=15001, end_ms=16100),
                          lambda rows: rows[0].update(end_ms=17),
                          lambda rows: rows[self.pos[0]].update(first_ms=""),
                          lambda rows: rows[self.pos[0]].update(first_ms=0),
                          lambda rows: rows[0].update(first_ms="3.5")):
            path.write_bytes(original)
            replace(path, operation)
            with self.assertRaises(ValueError):
                lt.score(self.root)
        path.write_bytes(original.replace(b"end_ms", b"end_ms,extra", 1))
        with self.assertRaises(ValueError):
            lt.score(self.root)
        path.write_bytes(original)
        replace(self.root / "order.csv", lambda rows: rows[0].update(speaker=99))
        with self.assertRaises(ValueError):
            lt.score(self.root)

    def test_invalid_adjudication_and_same_language(self):
        self.fill()
        for panel in lt.PANELS:
            replace(self.root / (panel + ".csv"), lambda rows: rows[self.neg[0]].update(correct_1=1))
        with self.assertRaises(ValueError):
            lt.score(self.root)
        for panel in lt.PANELS:
            replace(self.root / (panel + ".csv"),
                    lambda rows: rows[self.neg[0]].update(reply="answer", correct_1=1))
        with self.assertRaises(ValueError):
            lt.score(self.root)
        for reply, same, correct in (("none", "1", "0"), ("answer", "Y", "1"), ("pass", "0", "0")):
            with self.assertRaises(ValueError):
                lt._verdict(dict(parts="1", reply=reply, same=same, correct_1=correct, correct_2=""),
                            dict(parts=1, answerable=1))

    def test_cli_idempotent(self):
        self.fill()
        target = self.root / "aggregate.json"
        with mock.patch("sys.argv", ["live", "score", str(self.root)]), redirect_stdout(StringIO()):
            lt.main()
            first = target.read_bytes()
            self.assertEqual(json.loads(first)["batch"], self.batch)
            lt.main()
            self.assertEqual(first, target.read_bytes())
            for panel in lt.PANELS:
                replace(self.root / (panel + ".csv"), lambda rows: rows[self.pos[0]].update(correct_1=0))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                lt.main()
            self.assertEqual(first, target.read_bytes())

    def test_whole_row_and_both_parts(self):
        self.fill()
        i, j = [x for x in self.pos if self.plan[x]["parts"] == 2][:2]
        replace(self.root / "judge_a.csv", lambda rows: rows[i].update(same=0))
        replace(self.root / "judge_b.csv",
                lambda rows: rows[i].update(reply="clarify", correct_1=0, correct_2=0))
        replace(self.root / "judge_a.csv", lambda rows: rows[j].update(correct_1=0))
        replace(self.root / "judge_b.csv", lambda rows: rows[j].update(correct_2=0))
        self.assertEqual(lt.score(self.root), {"needs_review": 2})
        third = self.root / "adjudicate.csv"
        rows = lt._read(third, lt.JUDGE)
        self.assertTrue(all(not r["same"] and not r["correct_1"] and not r["reply"] for r in rows))
        replace(third, lambda rows: rows[0].update(reply="clarify", same=1, correct_1=0, correct_2=0))
        replace(third, lambda rows: rows[1].update(reply="answer", same=1, correct_1=1))
        with self.assertRaises(ValueError):
            lt.score(self.root)
        replace(third, lambda rows: rows[1].update(correct_2=0))
        report = lt.score(self.root)
        zh = report["languages"]["zh-TW"]
        self.assertEqual(report["agreement_count"], 298)
        self.assertEqual(zh["all"]["correct"], 98)
        self.assertEqual(zh["all"]["within"], 99)
        self.assertEqual(zh["detail"]["both_parts_correct"], 18)
        self.assertEqual(zh["detail"]["first_part_correct"], 19)
        self.assertEqual(zh["detail"]["second_part_correct"], 18)

    def test_random_private_tickets_and_slots(self):
        self.assertEqual(len(set(r["ticket"] for r in self.plan)), 300)
        self.assertTrue(set(r["ticket"] for r in self.plan).isdisjoint(
            r["ticket"] for r in lt.schedule(140022)))
        for lang in LANG:
            for room in lt.ROOMS:
                counts = Counter((r["order"] - 1) % 3 for r in self.plan
                                 if r["room"] == room and r["language"] == lang and not r["answerable"])
                self.assertEqual(sorted(counts.values()), [8, 8, 9])
