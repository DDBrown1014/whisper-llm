"""Regression checks for the paired GPU counts and saturation screen."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_results import check_gpu, load_csv, saturation


class TestDiagnostics(unittest.TestCase):
    def test_gpu(self):
        raw, scores = load_csv("gpu_counts"), load_csv("gpu_gap")
        self.assertEqual(check_gpu(raw, scores), len(scores))
        for key in ["tw_units", "fleurs_edits", "cv_n"]:
            with self.subTest(key=key):
                changed = [dict(raw[0], **{key: "42"}), *raw[1:]]
                with self.assertRaises(ValueError):
                    check_gpu(changed, scores)
        with self.assertRaises(ValueError):
            check_gpu(raw + [raw[0]], scores)

    def test_decision(self):
        rows = load_csv("saturation")
        result = saturation(rows)
        self.assertAlmostEqual(result["R"], 0.99934719)
        self.assertAlmostEqual(result["G"], 0.04552041)
        self.assertEqual(result["pass_R"], 1)
        self.assertEqual(result["pass_G"], 47)
        self.assertFalse(result["train_recalibration"])
        for k, v in (("V_C", "0"), ("S1_N88", "nan"), ("S2_values", "0")):
            with self.assertRaises(ValueError):
                saturation([dict(rows[0], **{k: v}), *rows[1:]])

    def test_no_selection_on_s2(self):
        # Good S2 values cannot change the scale chosen using S1.
        rows = load_csv("saturation")
        original = saturation(rows)
        changed = [dict(r, S2_N88="0") for r in rows]
        other = saturation(changed)
        self.assertEqual(original["scale_percent"], other["scale_percent"])
        self.assertEqual(original["G_en"], other["G_en"])
        self.assertNotEqual(original["G"], other["G"])

    def test_both_gates_required(self):
        rows = [dict(r, S1_N88="0", S2_N88="0") for r in load_csv("saturation")]
        self.assertFalse(saturation(rows)["train_recalibration"])
        for r in rows:
            r["U_C"] = str(2 * float(r["V_C"]))
        self.assertTrue(saturation(rows)["train_recalibration"])
        for r in rows:
            r["S2_N88"] = r["S2_N100"]
        self.assertFalse(saturation(rows)["train_recalibration"])
