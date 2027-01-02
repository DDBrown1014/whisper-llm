"""Check aggregate counts for the fixed-parameter replay. The speech stays private."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = json.loads((ROOT / "numerics106.json").read_text(encoding="utf-8"))


class ArithmeticTrace(unittest.TestCase):
    def test_masked_auxiliary_gradient(self):
        cases = DATA["shadow"]
        self.assertEqual([a["seed"] for a in cases], [106091, 964137])
        self.assertEqual([a["batches"] for a in cases], [15, 18])
        for a in cases:
            self.assertEqual(a["checked_layers"], 36 * a["batches"])
            self.assertEqual(a["head_equal"], a["batches"])
            self.assertEqual(a["changed_decisions"], 0)
            clipped, leaked, transmitted = a["ctc_counts"]
            self.assertGreater(clipped, 0)
            self.assertEqual(leaked, 0)
            self.assertGreater(transmitted, 0)
            self.assertEqual(a["fast_sat_matches"], [a["batches"], 0])
            self.assertEqual(a["fast_max_loss_errors"][0], 0)
            self.assertGreater(a["fast_max_loss_errors"][1], 0)
            for key in ("encoder_relative", "encoder_combined_relative"):
                series = a[key]
                self.assertEqual(len(series), 4)
                self.assertEqual(series, sorted(series))
                self.assertGreaterEqual(series[0], 0)
            self.assertLess(a["encoder_relative"][-1], 0.007)
            self.assertLess(a["encoder_combined_relative"][-1], 0.002)

    def test_attention_reconstruction(self):
        cases = DATA["backend"]
        self.assertEqual([a["seed"] for a in cases], [106091, 964137])
        for a in cases:
            self.assertEqual(a["samples"], 128)
            self.assertEqual(set(a["equal_hash_batches"]),
                             set("raw aug clean valid ids labels initial teacher".split()))
            self.assertEqual(set(a["equal_hash_batches"].values()), {128})
            self.assertEqual(a["teacher_same_switch"], 0)
            self.assertEqual(len(a["comparisons"]), 3)
            for comp in a["comparisons"]:
                self.assertEqual(comp["saturation"], 128)
                self.assertEqual(comp["loss_exact"], 128)
                self.assertEqual(comp["max_abs"], [0] * 4)

    def test_quantized_codes(self):
        for a in DATA["backend"]:
            rows = a["by_projection"]
            self.assertEqual(len(rows), 6 * 6 + 6 * 10)
            self.assertEqual(a["first_nonidentical"], [0] * 3 + [128] + [0] * 93)
            self.assertEqual([r[0] for r in rows[:3]], [0, 0, 0])
            self.assertGreater(rows[3][0], 0)
            for changed, either_zero, more_than_one, total in rows:
                self.assertTrue(0 <= either_zero and 0 <= more_than_one)
                self.assertTrue(either_zero + more_than_one <= changed <= total)
                self.assertGreater(total, 0)
            self.assertEqual(a["totals"], [sum(v) for v in zip(*rows)])
            changed, around_zero, multi, total = a["totals"]
            self.assertLess(a["rate"][0], changed / total)
            self.assertLess(changed / total, a["rate"][-1])
            self.assertEqual(a["rate"], sorted(a["rate"]))
            self.assertEqual(round(changed / total, 2), 0.18)
            self.assertEqual(round(around_zero / changed, 2), 0.24)
            self.assertEqual(round(multi / changed, 2), 0.04)
            for i in range(0, 36, 6):
                self.assertEqual([r[3] for r in rows[i:i + 6]],
                                 [128 * 12 * 1500 * 512 * m for m in [1, 1, 1, 1, 1, 4]])
