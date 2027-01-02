"""Validate the released mixed-batch gates and cross-device comparisons."""
from pathlib import Path
import json
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


class InputGradientChecks(unittest.TestCase):
    def test_preconditions(self):
        out = load("gates106")
        self.assertEqual({key: row["seed"] for key, row in out.items()},
                         dict(ba=101091, bb=101093, cnew=106091, cold=964137))
        for key, row in out.items():
            self.assertEqual(row["ctc"], 0.038 if key.startswith("c") else 0.0)
            self.assertEqual("initial" in row, key.startswith("c"))
            for chk in [row] + ([row["initial"]] if "initial" in row else []):
                n = chk["n"]
                self.assertEqual(n, 128)
                a, b = chk["before"], chk["after"]
                self.assertEqual(a["iv"], b["iv"])
                self.assertEqual(b["n"], chk["remain"] + chk["added"])
                self.assertLessEqual(chk["remain"], a["n"])
                for side in (a, b):
                    self.assertTrue(0 <= side["main_iv"] <= min(side["iv"], side["n"]))
                    self.assertEqual(side["clipped"], n)
                    self.assertTrue(1 <= side["effective"] <= 12)
                    self.assertLess(side["max_rel"], .0001)
                    self.assertEqual(len(side["norm_quantile"]), 6)
                    self.assertEqual(side["norm_quantile"], sorted(side["norm_quantile"]))
                expected = (a["n"] >= 13 and 4 * b["n"] <= 3 * a["n"]
                            and 0 < chk["dom_ratio"] < .5 and .5 <= chk["other_ratio"] <= 1.5)
                self.assertEqual(chk["ok"], expected)
                self.assertTrue(expected)
            self.assertEqual(row["added"], 0)
            self.assertEqual(row["after"]["main_iv"], row["after"]["n"])

    def test_trace_scope(self):
        trace = load("sync106")["trace"]
        self.assertEqual(set(trace), {"left", "right", "across", "no_ctc"})
        for key, row in trace.items():
            self.assertEqual(row["changed_dec"], 0)
            self.assertEqual(row["changed_enc"], 0 if key == "no_ctc" else 36)
            self.assertEqual(row["delta_norm"] == 0, key == "no_ctc")

    def test_checkpoints(self):
        d = load("sync106")
        self.assertEqual(d["seed"], 106091)
        self.assertEqual(set(d["comparisons"]), {"ordered", "combined", "original"})
        for version, rows in d["comparisons"].items():
            self.assertEqual([r["step"] for r in rows], [1, 2, 4, 8, 16, 32, 64])
            self.assertEqual(*rows[0]["loss"])
            for r in rows:
                self.assertEqual(set(r["matches"]), {"master", "params", "auxiliary", "ema"})
                self.assertTrue(all(v > 0 for v in r["norm"]))
                self.assertTrue(all(v > 0 for v in r["loss"]))
                if version == "ordered":
                    self.assertTrue(all(r["matches"].values()))
                    self.assertEqual(*r["norm"])
                    self.assertEqual(*r["loss"])
            if version != "ordered":
                self.assertFalse(rows[0]["matches"]["master"])
                self.assertNotEqual(*rows[-1]["loss"])

    def test_replay_identity_and_controls(self):
        rows = load("replay106")
        self.assertEqual([(r["seed"], r["arm"]) for r in rows],
                         [(i, a) for i in [101091, 101093] for a in ["ref", "run"]])
        for r in rows:
            self.assertEqual((r["steps"], r["recorded_steps"]), (3072, 13))
            self.assertEqual(r["clipped"], r["steps"])
            self.assertGreater(r["wall_to_end_step"], 0)
            self.assertGreater(r["peak_mib"], 0)
            values = r["quantiles"]
            self.assertEqual(sorted(values), values)
            self.assertEqual(len(values), 6)
            self.assertGreater(values[0], 1)
        for r in rows[::2]:
            self.assertTrue(r["same_archive_digest"])
            self.assertEqual(r["identical"], {"ema96.npz": 44166336,
                                               "frontend.npz": 943104,
                                               "layers.npz": 44166240})

    def test_upper_tail_and_step_ratios(self):
        rows = load("replay106")
        for ref, run in zip(rows[::2], rows[1::2]):
            self.assertEqual(ref["seed"], run["seed"])
            self.assertGreater(run["median_ratio"], 0)
            self.assertLess(run["median_ratio"], 1)
            for i in (1, 2, 3, 4, 5):
                self.assertLess(run["quantiles"][i], ref["quantiles"][i])
            self.assertLess(run["quantiles"][2], 10)
            self.assertGreater(ref["quantiles"][2], 500)


if __name__ == "__main__":
    unittest.main()
