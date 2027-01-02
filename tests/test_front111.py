"""Arithmetic checks for the offline paired speech enhancement study."""
import json
import math
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDY = json.loads((ROOT / "results/front111.json").read_text(encoding="utf8"))


class FrontEnd111(unittest.TestCase):
    def test_scope_and_timing(self):
        self.assertEqual(STUDY["routes"], ["q", "q_dtln", "f", "f_dtln"])
        self.assertEqual(STUDY["contrasts"], [
            "q_ce", "f_ce", "q_minus_f_ce",
            "q_error_rate", "f_error_rate", "q_minus_f_error_rate",
        ])
        self.assertEqual(STUDY["seeds"], [111031, 111032])
        self.assertEqual(STUDY["draws"], 8000)
        self.assertEqual(set(STUDY["groups"]), {"en", "zh"})
        host = STUDY["desktop"]
        self.assertEqual(host["passes"], 2 * 512 * 3)
        self.assertGreater(host["rtf_total"], 0)
        med, p95, p99 = host["clip_rtf_quantiles"]
        self.assertTrue(0 < med <= p95 <= p99 < math.inf)
        clean, r20, r12 = host["audio_seconds_one_model"]
        self.assertEqual(r20, r12)
        self.assertAlmostEqual(r20 - clean, 512 * 5120 / 16000)
        for count, largest, affected in zip(host["clipped_samples_one_model"],
                                            host["peak_clipped_per_clip"],
                                            host["clips_affected"]):
            self.assertTrue(0 <= affected <= 512)
            self.assertTrue(0 <= largest <= count <= affected * largest)
            self.assertGreaterEqual(count, affected)
            self.assertEqual(affected == 0, largest == 0)

    def test_losses_and_interaction(self):
        for lang, accounts, units in [("en", 256, 3706), ("zh", 153, 2585)]:
            g = STUDY["groups"][lang]
            self.assertEqual(g["segments"], 256)
            self.assertEqual(g["accounts"], accounts)
            for name in ("clean", "r20", "r12", "noise"):
                x = g[name]
                k = 2 if name == "noise" else 1
                self.assertEqual(x["conditions"], k)
                self.assertEqual(x["targets"], k * units)
                self.assertEqual(len(x["ci"]), 6)
                self.assertEqual(len(x["delta"]), 6)
                self.assertEqual(len(x["signs"]), 2)
                for signs in x["signs"]:
                    self.assertEqual(sum(signs), 256)
                for low, high in x["ci"]:
                    self.assertTrue(math.isfinite(low) and math.isfinite(high) and low <= high)
                for v in x["wrong"]:
                    self.assertTrue(isinstance(v, int) and 0 <= v <= x["targets"])
                for field, start, den in [("segment_ce", 0, 1), ("wrong", 3, k * units)]:
                    q0, q1, f0, f1 = x[field]
                    q, f = (q1 - q0) / den, (f1 - f0) / den
                    for j, check in enumerate([q, f, q - f]):
                        self.assertAlmostEqual(x["delta"][j + start], check, places=11)

    def test_two_noises_share_samples(self):
        for g in STUDY["groups"].values():
            for field, factor in [("wrong", 1), ("delta", 0.5),
                                  ("segment_ce", 0.5), ("token_ce", 0.5)]:
                total = g["noise"][field]
                for j, val in enumerate(total):
                    check = factor * (g["r20"][field][j] + g["r12"][field][j])
                    self.assertAlmostEqual(val, check, places=11)

    def test_frozen_decision(self):
        eligible = True
        for group in STUDY["groups"].values():
            raw, noise = group["clean"], group["noise"]
            gates = {
                "noise_ce": noise["ci"][0][1] < 0,
                "noise_errors": noise["wrong"][1] < noise["wrong"][0],
                "clean_ce": raw["delta"][0] <= 0.01,
                "clean_errors": (raw["wrong"][1] - raw["wrong"][0]) <= 0.005 * raw["targets"],
            }
            self.assertEqual(group["gates"], gates)
            eligible &= all(gates.values())
        self.assertEqual(STUDY["eligible"], eligible)
