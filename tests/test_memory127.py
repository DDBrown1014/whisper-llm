"""Checks for paired cross-attention, KV260 timing, and log-step concentration."""
import json
from pathlib import Path
from statistics import median
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


class MemoryTests(unittest.TestCase):
    def test_averaging_position(self):
        # With a bias, the residual and affine offset must each be counted once.
        x = np.array([.2, 1.2, -2.1])
        y = np.array([1.3, -.1, -2.8])
        w = np.array([[1., 1.], [0., -1.], [-1., 0.]])
        b = np.array([1.7, -2.])
        residual = np.array([.5, .75])

        def out(z, quantize):
            if quantize:
                z = np.clip(np.floor(z), -7, 7)
            return z @ w + b

        for quant in (False, True):
            before = residual + out((x + y)/2, quant)
            after = residual + (out(x, quant) + out(y, quant))/2
            swapped = residual + (out(y, quant) + out(x, quant))/2
            np.testing.assert_array_equal(swapped, after)
            self.assertEqual(np.allclose(before, after), not quant)
            np.testing.assert_allclose(residual + out(x, quant),
                                       residual + (out(x, quant) + out(x, quant))/2)

    def test_shared_direction_gate(self):
        v = read("memory127")
        self.assertEqual((v["protocol"], v["seed"], v["draws"]), (8305066173, 127031, 8000))
        self.assertEqual(v["modes"], ["raw", "prefix", "dual", "post", "pre"])
        prev = read("static113")["groups"]
        self.assertTrue(v["baseline_reproduced"])
        for key, obj in v["groups"].items():
            self.assertEqual((obj["segments"], obj["units"]), (1024, prev[key]["tokens"]))
            q, f = obj["q"], obj["f"]
            self.assertEqual(q["wrong"][0], prev[key]["wrong"][0])
            self.assertAlmostEqual(q["segment_ce"][0], prev[key]["segment_ce"][0], 10)
            self.assertEqual(q["accounts"], prev[key]["accounts"])
            for m in (q, f):
                diffs = [m["segment_ce"][i] - m["segment_ce"][j] for i, j in v["contrasts"]]
                np.testing.assert_allclose(diffs, m["delta"], atol=1e-13)
                self.assertAlmostEqual(m["retained"], diffs[0] / diffs[1])
            self.assertAlmostEqual(obj["post_q_minus_f"], q["delta"][0] - f["delta"][0])
            self.assertLess(abs(f["delta"][-1]), 4e-9)
            self.assertEqual(f["wrong"][3], f["wrong"][4])
            batches = 2 * ((obj["segments"] + v["batch"] - 1) // v["batch"])
            for row, outputs in zip(obj["calls"], (12, 6)):
                self.assertEqual(row[:4], [batches * k for k in (6, 12, 12, outputs)])
                self.assertEqual(row[4], 12 * obj["same_verified"])
            self.assertEqual(obj["calls"][2][4], 72 * obj["same_verified"])
        e, t = [v["groups"][k]["q"] for k in ("en", "zh")]
        passed = (e["delta"][0] <= -.008 and e["ci"][0][1] < 0 and e["delta"][1] < 0
                  and e["retained"] >= .60 and t["delta"][0] <= 0
                  and all(z["wrong"][3] <= z["wrong"][0] for z in (e, t)))
        self.assertTrue(passed and v["passed"])

    def test_target_timing(self):
        t = read("board127")
        self.assertEqual(t["protocol"], 8305237898)
        self.assertTrue(t["pc_tokens_match"] and t["cleanup_verified"] and t["tw_same_tokens"])
        self.assertEqual(len(t["rows"]), 6)
        for j, r in enumerate(t["rows"]):
            self.assertEqual((r["beam"], r["threads"], r["padding"], r["projections"]), (4, 4, 48, 96))
            self.assertFalse(r["limit_hit"] or r["audio_saved"])
            self.assertEqual(r["extra"], j in (1, 2))
            self.assertEqual(r["policy"], ("single", "dual", "shared")[j % 3])
            self.assertEqual(r["detected"], "en" if j < 3 else "zh-TW")
            self.assertEqual(len(r["warm"]), 5)
            for a, b, d, total in r["warm"]:
                self.assertAlmostEqual(a + b + d, total, 10)
                self.assertEqual(b > 0, r["extra"])
            self.assertEqual(median(z[-1] for z in r["warm"]), r["median"])
        dual, shared = (r["median"] for r in t["rows"][1:3])
        self.assertAlmostEqual(t["saved_english_pct"], (1 - shared / dual) * 100)
        self.assertEqual(t["time_pass"], shared <= 1.8 and shared <= dual * .85)
        self.assertTrue(t["english_name_error"])
        self.assertEqual(len({z["tokens"] for z in t["rows"][3:]}), 1)

    def test_directions_recomputed(self):
        b, x, y = [read(k) for k in ("scale126b", "scale126x", "projections126")]
        self.assertEqual(y["protocol"], 8305155649)
        self.assertTrue(y["repeat_identical"])
        self.assertAlmostEqual(y["previous_seconds"], b["elapsed"] + x["elapsed"])
        self.assertLess(y["elapsed"] + y["previous_seconds"], 1800)
        for name, key in (("initial", "original_concentration"), ("reverse", "reverse_concentration")):
            for i, pair in enumerate(y[name]):
                self.assertEqual([p["index"] for p in pair], [49, 43])
                self.assertEqual([p["name"] for p in pair], [
                    "model.decoder.layers.1.self_attn.out_proj",
                    "model.decoder.layers.0.encoder_attn.out_proj"])
                self.assertAlmostEqual(pair[0]["energy"], x[key][i]["max_abs"]**2/96)
                self.assertLess(sum(p["energy"]**2 for p in pair), 1/x[key][i]["neff"])
        for key, other in (("first_expected", x["reverse"]), ("reverse_expected", b)):
            for j, row in enumerate(y[key]):
                coeff = -96 * x["cos_folds"][j] * other["scales"][j]
                np.testing.assert_allclose(row, np.multiply([.005, .010, .020], coeff), atol=1e-13)
