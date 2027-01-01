"""Check the published source counts, clustered estimates, QAT probes and warm ARM timings."""
import csv
import json
import statistics
import unittest
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


def rate(counts, factor=1):
    p = 100 * np.array(counts) / (factor * np.array([2221, 3090, 1232]))
    return np.append(p, p @ [0.5, 0.25, 0.25])


class MixTests(unittest.TestCase):
    def test_alignment_and_counting(self):
        with (D / "development.csv").open(encoding="utf-8-sig") as f:
            dev = {(r["model"], r["condition"]): r for r in csv.DictReader(f)}
        x = read("mix100.json")
        cases = x["conditions"]
        self.assertEqual(list(cases), ["clean", "near", "office", "difficult", "fan", "crowd"])
        for c, record in cases.items():
            for arm, key in [("single", "othercv143"), ("shift", "time98_shift"), ("mix", "time98_mix")]:
                if arm == "mix" and c != "clean":
                    continue
                row = dev[key, c]
                self.assertEqual([int(row[f"{k}_edits"]) for k in ("tw", "fleurs", "cv")], record["edits"][arm])
                self.assertEqual(int(row["wrong_lang"]), record["wrong_lang"])
                self.assertEqual(int(row["length_cap"]), 0)
            self.assertEqual(record["cap"], 0)
            self.assertTrue(0 <= record["zero_edit"] <= 563)
        self.assertEqual(cases["clean"]["zero_edit"], int(dev["time98_mix", "clean"]["zero_edit"]))
        for c in list(cases) + ["combined"]:
            n = 6 if c == "combined" else 1
            table = x["all_six"] if n == 6 else cases[c]
            for ref in ("single", "shift"):
                r = table[ref]
                self.assertEqual(r["segments"], 563)
                self.assertEqual(sum(r[k] for k in ["wins", "ties", "losses"]), 563)
                self.assertEqual(r["units"], [n * k for k in [2221, 3090, 1232]])
                self.assertEqual((r["seed"], r["draws"]), (970120, 8000))
                for key, metric in [(ref, "baseline_pct"), ("mix", "candidate_pct")]:
                    counts = np.sum([s["edits"][key] for s in cases.values()], axis=0) if n == 6 else table["edits"][key]
                    np.testing.assert_allclose(rate(counts, n), r[metric], rtol=0, atol=6e-9)
                np.testing.assert_allclose(np.subtract(r["candidate_pct"], r["baseline_pct"]), r["delta_pp"], atol=2e-8)
                for lo, hi in r["ci95_pp"]:
                    self.assertLessEqual(lo, hi)

    def test_stopping_rule(self):
        x = read("mix100.json")
        raw = x["conditions"]["clean"]
        delta = raw["single"]["delta_pp"][:3]
        all_rows = list(x["conditions"].values())
        shift = [s["shift"]["delta_pp"][-1] for s in all_rows]
        gates = dict(clean_single_known=max(delta) <= 0 and min(delta) < 0 and
                     raw["cap"] == 0 and raw["wrong_lang"] <= 1,
                     mean=statistics.mean(shift) <= -0.15, worst=max(shift) <= 0.30,
                     cap=not any(r["new_cap_vs_shift"] for r in all_rows[1:]))
        self.assertEqual(gates, x["gates"])
        self.assertEqual(x["advance"], all(gates.values()))
        self.assertFalse(x["advance"])
        self.assertEqual(max(shift), x["conditions"]["fan"]["shift"]["delta_pp"][-1])
        lo, hi = x["all_six"]["shift"]["ci95_pp"][-1]
        self.assertTrue(lo < 0 < hi)


class Checks101(unittest.TestCase):
    def test_training_only_gate(self):
        x = read("gate101.json")
        self.assertEqual([p["seed"] for p in x["probes"]], [101091, 101093])
        self.assertEqual((x["draws"], x["rng"], x["rho"]), (8000, 970120, 0.0005))
        for p in x["probes"]:
            a = np.array(p["trials"])
            self.assertEqual(a.shape, (64, 5))
            self.assertEqual(len(p["changes"]), 96)
            self.assertGreater(min(p["changes"]), 0)
            self.assertEqual(sum(p["changes"]), a[:, 4].sum())
            self.assertAlmostEqual(np.median(a[:, 3]), p["median_gradient_difference"])
            diff = a[:, 1] - a[:, 2]
            self.assertAlmostEqual(diff.mean(), p["mean_diff"])
            self.assertAlmostEqual(np.mean(a[:, 1] - a[:, 0]), p["rise"])
            draws = np.random.default_rng(x["rng"]).integers(64, size=(x["draws"], 64))
            ci = np.percentile(diff[draws].mean(1), [2.5, 97.5])
            np.testing.assert_allclose(ci, p["ci"], atol=1e-9, rtol=0)
            self.assertTrue(p["rise"] > 0 and ci[0] > 0)

    def test_replay_times(self):
        x = read("board101.json")
        self.assertEqual((x["threads"], x["beam"], x["padding"], x["repeats"]), (4, 4, 48, 5))
        self.assertTrue(x["cleaned"])
        self.assertEqual(x["desktop_matches"], 6)
        runs = {(r["language"], r["mode"]): r for r in x["measurements"]}
        self.assertEqual(len(runs), 6)
        for (lang, mode), r in runs.items():
            self.assertEqual(r["second"], lang == "en" and mode != "single")
            self.assertEqual(len(r["times"]), 5)
            for a, b, d, t in r["times"]:
                self.assertAlmostEqual(a + b + d, t)
                self.assertEqual(b > 0, r["second"])
            self.assertAlmostEqual(r["median"], statistics.median(t[3] for t in r["times"]))
            self.assertAlmostEqual(r["rtf"], r["median"] / r["audio"])
        save = (1 - runs["en", "paired"]["median"] / runs["en", "dual"]["median"]) * 100
        self.assertAlmostEqual(save, x["saved_pct"])
        self.assertEqual(x["passed"], save >= 10)
        self.assertFalse(x["passed"])
