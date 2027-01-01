"""Checks for the language split and the frozen-gate scorer."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import second_pass as sp
from tools.check_results import load_csv
from tools.paired_counts import GROUPS, compare


def sample(seed, score):
    rng = np.random.default_rng(seed)
    out = {}
    for g, n in GROUPS.items():
        ref, new = rng.integers(0, 5, n), rng.integers(0, 5, n)
        out[g] = [(8, int(a), int(b), float(score(a, b, rng))) for a, b in zip(ref, new)]
    return out


class TestSecondPass(unittest.TestCase):
    def test_language_split_matches_published_delta(self):
        split = sp.by_language(load_csv("development"))
        saved = {r["condition"]: float(r["delta_pp"]) for r in load_csv("paired") if r["model"] == "time98_shift"}
        self.assertEqual(set(split), set(saved))
        for c, r in split.items():
            self.assertAlmostEqual(r["delta_always"], saved[c], places=5)
            self.assertAlmostEqual(r["delta_english_only"] + r["delta_tw"], r["delta_always"])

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
        head = "group,position,units,baseline,candidate,score\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.csv"
            for body in ("twdev,0,5,1,0,nan\n", "twdev,0,5,1,0,\n", "twdev,1,5,1,0,1\n", "x,0,5,1,0,1\n"):
                path.write_text(head + body, encoding="utf8")
                with self.assertRaises(ValueError):
                    sp.read_scored(path)
        with self.assertRaises(ValueError):
            sp.evaluate(sample(5, lambda a, b, rng: 0), 0, strict=True)


if __name__ == "__main__":
    unittest.main()
