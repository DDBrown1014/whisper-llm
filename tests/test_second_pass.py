"""Checks for the language split and the frozen-gate scorer."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.reference import edits
from tools import second_pass as sp
from tools.check_results import load_csv
from tools.paired_counts import GROUPS, UNITS, compare


def sample(seed, score):
    rng = np.random.default_rng(seed)
    out = {}
    for g, n in GROUPS.items():
        ref, new = rng.integers(0, 5, n), rng.integers(0, 5, n)
        out[g] = [(8, int(a), int(b), float(score(a, b, rng)), 1) for a, b in zip(ref, new)]
    return out


class TestSecondPass(unittest.TestCase):
    def test_language_split_matches_published_delta(self):
        split = sp.by_language(load_csv("development"))
        saved = {r["condition"]: float(r["delta_pp"]) for r in load_csv("paired") if r["model"] == "time98_shift"}
        self.assertEqual(set(split), set(saved))
        for c, r in split.items():
            self.assertAlmostEqual(r["delta_always"], saved[c], places=5)
            self.assertAlmostEqual(r["delta_english_only"] + r["delta_tw"], r["delta_always"])

    def test_route_correction_recovers_actual_routing(self):
        rng, names = np.random.default_rng(6), ("tw", "fleurs", "cv")
        by_reference = by_route = 0.0
        misrouted = []
        for m, name in enumerate(names):
            for i in range(40):
                base, dual = map(int, rng.integers(0, 30, 2))
                wrong = i % 13 == 0
                points = (dual - base) * 100 * sp.WEIGHT[m] / UNITS[m]
                by_reference += points * (m > 0)
                by_route += points * ((m > 0) != wrong)
                if wrong:
                    misrouted.append((name, base, dual))
        self.assertNotAlmostEqual(by_reference, by_route)
        self.assertAlmostEqual(by_reference + sp.routing_correction(misrouted), by_route)
        self.assertEqual(sp.routing_correction([]), 0)

    def test_one_misrouted_segment_can_cross_the_line(self):
        # Invented sentences: one Chinese clip decoded as English, scored by character.
        base, n = edits("今天天氣很好", "Good day", "zh-TW")
        dual, _ = edits("今天天氣很好", "Today the weather is good", "zh-TW")
        self.assertEqual((base, dual, n), (7, 21, 6))
        shift = sp.routing_correction([("tw", base, dual)])
        rows = load_csv("development")
        split = sp.by_language(rows)
        mean = np.mean([r["delta_english_only"] for r in split.values()])
        self.assertLess(mean, -0.43)
        self.assertGreater(mean + shift / len(split), -0.43)
        self.assertGreater(split["office"]["delta_english_only"] + shift, 0)

    def test_margin_is_the_smallest_change(self):
        rows = load_csv("development")
        split, margin = sp.by_language(rows), sp.routing_margin(rows)
        self.assertEqual(margin["office"], {"wrong_lang": 1, "edits_to_erase_gain": {"tw": 2, "fleurs": 5, "cv": 2}})
        for c, r in margin.items():
            for metric, k in r["edits_to_erase_gain"].items():
                sign = 1 if metric == "tw" else -1
                moved = [split[c]["delta_english_only"] + sp.routing_correction([(metric, 50, 50 + sign * j)])
                         for j in (k - 1, k)]
                self.assertLessEqual(moved[0], 0)
                self.assertGreater(moved[1], 0)

    def test_codex_backfill_matches_the_estimate(self):
        # Net edit change on misrouted Common Voice clips, from the PR 1 report.
        moved = {"clean": 0, "near": 0, "office": 0, "difficult": -2, "fan": -6, "crowd": 0}
        actual = {"clean": -.2997, "near": -.4092, "office": -.03555, "difficult": -1.3074, "fan": -.2068, "crowd": -.4665}
        split = sp.by_language(load_csv("development"))
        got = {c: split[c]["delta_english_only"] + sp.routing_correction([("cv", 0, d)]) for c, d in moved.items()}
        for c in actual:
            self.assertAlmostEqual(got[c], actual[c], delta=6e-5)
        always = np.mean([r["delta_always"] for r in split.values()])
        self.assertAlmostEqual(np.mean(list(got.values())), -.45418, places=5)
        self.assertAlmostEqual(100 * np.mean(list(got.values())) / always, 59.85, places=2)

    def test_auc_can_pass_while_the_gate_does_harm(self):
        # (edit change, score): three small wins, one large loss, four unchanged.
        block = [(-1, .9), (-1, .8), (-1, .7), (6, .75)] + [(0, .1)] * 4
        rows = [(i, 10, 10, 10 + d, s, 1) for i in range(100) for d, s in block]
        same = {g: [(10, 10, 10, 0.0, 1)] for g in GROUPS}
        same["cvdev"] = [r[1:] for r in rows]
        self.assertAlmostEqual(sp.auc(same), 2 / 3)
        out = sp.all_rows(rows, .5, draws=500)
        self.assertEqual(out["coverage_all"], .5)
        self.assertAlmostEqual(out["net_pp"], 100 * 3 / 80)
        self.assertAlmostEqual(out["excess_pp"], 100 * 1.5 / 80)
        self.assertLess(out["edits_saved_per_pass"]["gated"], 0)

    def test_unchanged_rows_cost_passes_that_auc_hides(self):
        changed = [(-1, .9), (-1, .9), (1, .1)]
        result = {}
        for s in (.1, .9):
            block = changed + [(0, s)] * 7
            result[s] = sp.all_rows([(i, 10, 10, 10 + d, x, 1) for i, (d, x) in enumerate(block)], .5, draws=50)
        # Same changed rows, hence AUC 1 and the same net gain, but 2 passes against 9.
        self.assertEqual(result[.1]["net_pp"], result[.9]["net_pp"])
        self.assertEqual([result[s]["coverage_all"] for s in (.1, .9)], [.2, .9])
        self.assertAlmostEqual(result[.1]["edits_saved_per_pass"]["gated"], 1)
        self.assertAlmostEqual(result[.9]["edits_saved_per_pass"]["gated"], 2 / 9)
        self.assertLess(result[.1]["excess_pp"], result[.9]["excess_pp"])

    def test_blind_draws_use_eligible_rows_only(self):
        # Two eligible rows improve equally, so choosing one of them shows no skill.
        pair = [(0, 10, 5, 4, .9, 1), (1, 10, 5, 4, .1, 1)]
        for extra in (0, -6, 6):
            # Routed to Chinese: a high score or recorded change must not matter.
            rows = pair + [(2, 10, 9, 9 + extra, .9, 0), (3, 10, 9, 9 + extra, .9, 0)]
            out = sp.all_rows(rows, .5, draws=50)
            self.assertEqual((out["excess_pp"], out["net_pp"]), (0, -2.5))
            self.assertEqual((out["coverage_all"], out["coverage_eligible"]), (.25, .5))
            # Drawing from all four rows would invent skill, or harm, from nothing.
            naive = 100 * (-1 - (-2 + 2 * extra) / 4) / 40
            self.assertNotEqual(naive, 0)
            groups = {g: [(10, 5, 5, 0.0, 1)] for g in GROUPS}
            groups["cvdev"] = [r[1:] for r in rows]
            scored = sp.evaluate(groups, .5, draws=50)
            self.assertEqual(scored["delta_pp"]["gated_minus_random"], 0)
            self.assertEqual(scored["eligible"]["cv"], 2)

    def test_no_eligible_rows(self):
        out = sp.all_rows([(i, 10, 5, 4, .9, 0) for i in range(4)], .5, draws=50)
        self.assertEqual((out["net_pp"], out["excess_pp"], out["eligible"]), (0, 0, 0))
        self.assertIsNone(out["edits_saved_per_pass"]["always"])

    def test_all_rows_resamples_accounts(self):
        # One account holds every change, so the interval must reach zero.
        rows = [(0, 10, 5, 4, 1.0, 1)] * 20 + [(i, 10, 5, 5, 0.0, 1) for i in range(1, 21)]
        out = sp.all_rows(rows, .5)
        self.assertEqual(out["accounts"], 21)
        self.assertEqual(out["net_ci95_pp"][1], 0)
        for bad in ([], [(0, 0, 1, 1, 0.5, 1)], [(0, 5, 1, 1, float("nan"), 1)], [(0, 5, 1, 1, 0.5)]):
            with self.assertRaises(ValueError):
                sp.all_rows(bad, .5)

    def test_always_and_never(self):
        data = sample(3, lambda a, b, rng: 0)
        plain = compare({g: [r[:3] for r in rows] for g, rows in data.items()})
        on, off = sp.evaluate(data, 0), sp.evaluate(data, 1)
        # Same strata order, seed and draws as the published paired intervals.
        self.assertAlmostEqual(on["delta_pp"]["gated_minus_single"], plain["delta_pp"][-1])
        np.testing.assert_allclose(on["ci95_pp"]["gated_minus_single"], plain["ci95_pp"][-1])
        for r in (on, off):
            np.testing.assert_allclose(r["ci95_pp"]["gated_minus_random"], [0, 0], atol=1e-12)
        self.assertEqual(off["delta_pp"]["gated_minus_single"], 0)
        self.assertEqual(on["auc_win_over_loss"], 0.5)

    def test_oracle_beats_chance_and_noise_does_not(self):
        good = sp.evaluate(sample(4, lambda a, b, rng: a - b), 1, draws=500)
        self.assertEqual(good["auc_win_over_loss"], 1)
        self.assertLess(good["ci95_pp"]["gated_minus_random"][1], 0)
        blind = sp.evaluate(sample(4, lambda a, b, rng: rng.random()), 0.5, draws=500)
        low, high = blind["ci95_pp"]["gated_minus_random"]
        self.assertTrue(low < 0 < high)

    def test_rejects_bad_input(self):
        head = "group,position,units,baseline,candidate,score,eligible\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.csv"
            for body in ("twdev,0,5,1,0,nan,1\n", "twdev,0,5,1,0,,1\n", "twdev,1,5,1,0,1,1\n",
                         "x,0,5,1,0,1,1\n", "twdev,0,5,1,0,1,\n", "twdev,0,5,1,0,1,2\n"):
                path.write_text(head + body, encoding="utf8")
                with self.assertRaises(ValueError):
                    sp.read_scored(path)
        with self.assertRaises(ValueError):
            sp.evaluate(sample(5, lambda a, b, rng: 0), 0, strict=True)


if __name__ == "__main__":
    unittest.main()
