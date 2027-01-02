"""Static channel correction is evaluated only against the unmodified parent."""
import json
from pathlib import Path
import unittest


D = json.loads((Path(__file__).resolve().parents[1] / "results/static113.json").read_text(encoding="utf-8"))


class StaticOffset(unittest.TestCase):
    def test_fit_and_energy(self):
        self.assertEqual((D["fit"], D["fit_accounts"], D["active_biases"], D["rows"]),
                         (1024, 589, 78, 58368))
        self.assertEqual(D["order"], ["original", "plus", "minus"])
        detail = D["detail"]["groups"]
        for name in ("fit", "en", "zh"):
            group = detail[name]
            aggregate = D["fitted"] if name == "fit" else D["groups"][name]["residual"]
            for key, value in aggregate.items():
                self.assertEqual(value, group["active"][key])
            for field, r in group.items():
                self.assertEqual(r["channels"], detail["fit"][field]["channels"])
                self.assertEqual(r["mean_abs_fit"], detail["fit"][field]["mean_abs_fit"])
                self.assertLessEqual(r["mean_abs_fit"], r["rms_fit"])
                self.assertTrue(0 < r["rms_fit"] <= r["max_abs_fit"] <= 0.5)
                # Text prefixes and audio have different lengths in the joint total.
                if field == "active":
                    text_channels = r["channels"] - group["audio"]["channels"]
                    self.assertEqual((r["elements"] - group["audio"]["elements"]) % text_channels, 0)
                    if name != "fit":
                        prefixes = D["groups"][name]["tokens"] + 3 * 1024
                        self.assertEqual(r["elements"] - group["audio"]["elements"], prefixes * text_channels)
                else:
                    self.assertEqual(r["elements"] % r["channels"], 0)
                self.assertTrue(0 < r["energy"] <= r["elements"] / 4)
                for a, key in ((1, "full"), (0.5, "half")):
                    gain = (a * r["twice_mean_dot"] - a*a * r["change_energy"]) / r["energy"]
                    self.assertAlmostEqual(gain, r[key], places=11)
                if name == "fit" and not field.endswith("_pad"):
                    self.assertAlmostEqual(r["half"], 0.75*r["full"], places=11)
                if field.endswith("_pad"):
                    ref = group[field[:-4]]
                    self.assertEqual(r["mean_abs_fit"], ref["mean_abs_fit"])
                    self.assertEqual(r["elements"] + ref["elements"], 1024 * 1500 * r["channels"])
        self.assertEqual(detail["fit"]["active"]["channels"], 58368)
        self.assertEqual(detail["fit"]["audio"]["channels"], 27648)

    def test_directions(self):
        self.assertEqual((D["draws"], D["batch"]), (8000, 12))
        en, zh = (D["groups"][k] for k in ("en", "zh"))
        for g, units, groups, seed in ((en, 14770, 1024, 113031), (zh, 9782, 153, 113032)):
            self.assertEqual((g["tokens"], g["segments"], g["accounts"], g["seed"]),
                             (units, 1024, groups, seed))
            self.assertTrue(all(0 < v < units for v in g["wrong"]))
            for j, delta in enumerate(g["delta"]):
                self.assertAlmostEqual(g["segment_ce"][1+j] - g["segment_ce"][0], delta, places=11)
                lo, hi = g["ci"][j]
                self.assertLessEqual(lo, delta)
                self.assertLessEqual(delta, hi)
        passed = (en["delta"][0] <= -0.004 and en["ci"][0][1] < 0 and zh["delta"][0] < 0
                  and all(g["wrong"][1] < g["wrong"][0] and g["delta"][1] > 0 for g in (en, zh)))
        self.assertEqual(D["passed"], passed)
        self.assertFalse(passed)
