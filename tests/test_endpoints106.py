"""Public arithmetic and gate checks for the two paired gradient studies."""
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"
UNITS = [2221, 3090, 1232]
HISTORY = [341, 419, 235]


def rates(edits):
    t, f, c = [100 * a / b for a, b in zip(edits, UNITS)]
    return [t, f, c, (2 * t + f + c) / 4]


def delta(u, v):
    return [a - b for a, b in zip(rates(u), rates(v))]


def load(prefix, study):
    return json.loads((ROOT / f"{prefix}106{study}.json").read_text(encoding="utf8"))


class Controls106(unittest.TestCase):
    def paired(self, study, seeds, steps):
        d = load("paired", study)
        self.assertEqual(len(d["models"]), 4)
        self.assertEqual(len(d["pairs"]), 2)
        self.assertEqual(len(d["baseline"]), 4)
        for j, row in enumerate(d["models"]):
            self.assertEqual(row["steps"], steps)
            self.assertEqual(row["seed"], seeds[j // 2])
            self.assertEqual(row["cpu_checks"], [96, 675840, 14336])
            self.assertEqual(row["units"], UNITS)
            self.assertTrue(0 <= row["exact"] <= 563)
            self.assertEqual(row["model"], d["baseline"][j]["model"])
            self.assertEqual(d["baseline"][j]["vs"], "othercv143")
            self.compare(row["rates"], rates(row["edits"]))
            self.compare(d["baseline"][j]["delta_pp"], delta(row["edits"], HISTORY))
        for i, pair in enumerate(d["pairs"]):
            cand, base = d["models"][2*i:2*i+2]
            self.assertEqual((pair["model"], pair["vs"]), (cand["model"], base["model"]))
            self.compare(pair["delta_pp"], delta(cand["edits"], base["edits"]))
        curves = [v["delta_pp"] for v in d["pairs"]]
        self.compare(d["joint"]["delta_pp"], [(a + b) / 2 for a, b in zip(*curves)])
        self.assertEqual(d["joint"]["segments"], 563)
        self.assertEqual(d["joint"]["units"], [2 * k for k in UNITS])
        first = d["models"][0]
        diff = [u - v for u, v in zip(first["edits"], HISTORY)]
        primary = max(diff) <= 0 and min(diff) < 0 and first["lid_errors"] <= 1 and first["caps"] == 0
        both = all(t[-1] < 0 for t in curves)
        self.assertEqual(d["passed_both"], both)
        self.assertEqual(d["primary"], primary)
        self.assertEqual(d["advance"], both and primary)
        self.assertEqual(d["consistent_gain"], both and d["joint"]["ci95_pp"][-1][1] < 0)

    def compare(self, actual, expected):
        self.assertEqual(len(actual), 4)
        for u, v in zip(actual, expected):
            self.assertAlmostEqual(u, v, places=10)

    def codes(self, study, seeds):
        d = load("codes", study)
        self.assertEqual(d["arms"], ["reference", "mask"])
        self.assertEqual(d["greedy_segments"], [160, 80])
        self.assertEqual(d["greedy_units"], [1280, 1704])
        self.assertEqual([r["seed"] for r in d["entries"]], seeds)
        for case in d["entries"]:
            blocks = case["blocks"]
            self.assertEqual([r[0] for r in blocks], [18874368, 3145728, 22020096])
            self.assertEqual([sum(a) for a in zip(*blocks)], case["total"])
            self.assertEqual(case["total"][0], 44040192)
            self.assertEqual(case["total"][6], 67584)
            for n, a, b, dif, opposite, changed, rows, shared in blocks:
                self.assertTrue(0 <= a <= n and 0 <= b <= n)
                self.assertTrue(0 <= shared <= min(a, b))
                self.assertTrue(abs(a - b) <= dif <= a + b - 2 * shared)
                self.assertTrue(0 <= opposite <= dif)
                self.assertTrue(0 <= changed <= min(rows, dif))

    def test_short(self):
        seeds = [101091, 101093]
        self.codes("b", seeds)
        self.paired("b", seeds, 3072)


    def test_long(self):
        seeds = [106091, 964137]
        self.codes("c", seeds)
        self.paired("c", seeds, 12288)
        d = load("paired", "c")
        self.assertEqual([row["seed"] for row in d["controls"]], seeds)
        for record in d["controls"]:
            self.assertTrue(record["same_first_loss"] and record["same_spoken_schedule"])
            self.assertEqual(record["spoken_distinct"], 8887)
            self.assertEqual(record["matched_intervals"], 6)
            self.assertEqual([arm["arm"] for arm in record["arms"]], ["run", "ref"])
            for arm in record["arms"]:
                values = [0] + arm["clipped_cumulative"]
                self.assertEqual(len(values), 7)
                self.assertTrue(all(0 <= y - x <= 2048 for x, y in zip(values, values[1:])))
        self.assertEqual(d["controls"][1]["matched_143_intervals"], 6)
