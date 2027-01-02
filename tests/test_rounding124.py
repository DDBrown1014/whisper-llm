import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(suffix):
    return json.loads((ROOT / ("rounding124" + suffix + ".json")).read_text(encoding="utf8"))


def mix(values):
    tw, iv, en = values
    return (tw + iv + 2 * en) / 4


class CheckRounding(unittest.TestCase):
    def test_reference_prefixes(self):
        a = read("a")
        self.assertEqual(a["protocol"], 8302951439)
        self.assertEqual((a["seed"], a["draws"]), (124071, 8000))
        for model, groups in a["per_model"].items():
            values = []
            for k, n in zip(("tw", "iv", "en"), (15161, 97213, 42754)):
                g = groups[k]
                self.assertEqual((g["segments"], g["tokens"]), (1536, n))
                self.assertEqual(a["teacher"][k]["tokens"], n)
                disagreement, q, c = g["counts"]
                self.assertTrue(abs(q - c) <= disagreement <= q + c)
                m = g["mean"].copy()
                for idx in (3, 5, 7):
                    m[idx] -= m[idx - 1]
                values.append(m)
            comp = a["paired"][model]
            for j, v in enumerate(zip(*values)):
                self.assertAlmostEqual(mix(v), comp["delta"][j])
                lo, hi = comp["interval"][j]
                self.assertLessEqual(lo, hi)
        control = a["paired"]["othercv143"]
        passed = (control["delta"][5] <= -.008 and control["interval"][5][1] < 0 and
                  all(r["mean"][5] <= r["mean"][4] and r["counts"][2] <= r["counts"][1]
                      for r in a["per_model"]["othercv143"].values()) and
                  all(r["delta"][5] < 0 for r in a["paired"].values()))
        self.assertEqual(passed, a["passed"])

    def test_free_decode(self):
        b = read("b")
        self.assertEqual(b["protocol"], 8303030785)
        self.assertEqual((b["seed"], b["draws"]), (124081, 8000))
        self.assertEqual(b["paths"], ["q", "c", "teacher"])
        self.assertEqual(b["control"], b["batch"] * 3)
        self.assertEqual(b["batch"], 12)
        self.assertTrue(0 <= b["bound"] <= .5)
        self.assertGreaterEqual(b["calls"], 384 * 96)
        rates = []
        for k, n in zip(("tw", "iv", "en"), (12444, 83564, 34345)):
            leaf = b["items"][k]
            self.assertEqual(leaf["n"], 1536)
            self.assertEqual(leaf["units"], n)
            self.assertEqual([sum(x) for x in zip(*leaf["split_counts"])], leaf["edits"] + [n])
            self.assertEqual(len(leaf["split_counts"]), 3 if k == "en" else 1)
            for i in range(3):
                self.assertTrue(0 <= leaf["exact"][i] <= 1536)
                self.assertTrue(0 <= leaf["empty"][i] <= 1536 - leaf["exact"][i])
                self.assertGreaterEqual(leaf["edits"][i], 1536 - leaf["exact"][i])
                self.assertAlmostEqual(100 * leaf["edits"][i] / n, leaf["rates"][i])
            rates.append(leaf["rates"])
        for i, col in enumerate(zip(*rates)):
            self.assertAlmostEqual(mix(col), b["weighted"][i])
        rates.append(b["weighted"])
        for name, x, y in (("c_q", 1, 0), ("teacher_q", 2, 0), ("c_teacher", 1, 2)):
            for i, row in enumerate(rates):
                self.assertAlmostEqual(row[x] - row[y], b["comparisons"][name]["delta_pp"][i])
                low, high = b["comparisons"][name]["ci95_pp"][i]
                self.assertLessEqual(low, high)
        d = b["comparisons"]["c_q"]
        tw, iv, en, main = d["delta_pp"]
        caps = sum(r["hit"][1] - r["hit"][0] for r in b["items"].values())
        passed = main <= -.5 and d["ci95_pp"][3][1] < 0 and tw <= 0 and iv <= 0 and en < 0 and caps <= 0
        self.assertTrue(read("a")["passed"])
        self.assertEqual(b["passed"], passed)

    def test_english_labels_and_weights(self):
        b = read("b")
        a = b["annotations"]
        rows = b["items"]["en"]["split_counts"]
        for idx, k in enumerate(["en", "cv", "lib"]):
            self.assertEqual(a[k]["ref_units"], rows[idx][3])
        self.assertEqual(a["en"], dict(raw=512, unequal=9, text_units=10913, ref_units=10905))
        self.assertEqual(sum(a[k]["unequal"] for k in ("tw", "iv", "cv", "lib")), 0)
        d = b["comparisons"]["c_q"]["delta_pp"]
        self.assertAlmostEqual((d[0] + d[2]) / 2, -.50790184)
        core = d[0] / 2 + sum(25 * (c - q) / n for q, c, _, n in rows[:2])
        self.assertAlmostEqual(core, -.46754006)

    def test_four_students(self):
        d = read("c")
        self.assertEqual((d["protocol"], d["addition"]), (8303741541, 8303823427))
        self.assertEqual((d["draws"], d["seed"]), (8000, 124091))
        self.assertTrue(d["ordered"] and d["disjoint"])
        self.assertEqual(d["models"], ["othercv143", "same124", "teach124", "soft124", "round124"])
        self.assertEqual(d["per_model"]["othercv143"], read("a")["per_model"]["othercv143"])
        self.assertEqual(set(d["code_changes"]), set(d["models"][1:]))
        self.assertEqual(set(d["train"]), set(d["models"][1:]))
        for name, arm in d["train"].items():
            self.assertEqual(arm["protocol"], 8303741541)
            self.assertEqual((arm["seed"], arm["steps"], arm["verified"]), (101093, 256, 675840))
            self.assertEqual(arm["n_unique"], d["n_unique"])
            self.assertEqual(arm["identical"], 256 if name == "same124" else 1)
            self.assertGreater(d["code_changes"][name], 0)
        self.assertLess(sum(x["elapsed"] for x in d["train"].values()) + d["elapsed"], 2700)

    def test_student_comparisons(self):
        d = read("c")
        self.assertEqual(d["metrics"], ["q", "c", "gap", "entropy_q", "entropy_c",
                                        "miss_q", "miss_c", "disagree", "kl"])
        for name, values in zip(d["models"], d["weighted"]):
            z = d["per_model"][name]
            w = [mix([z[k]["mean"][i] for k in ("tw", "iv", "en")]) for i in range(8)]
            expected = [w[4], w[5], w[4]-w[5], w[2], w[3], w[6], w[7], w[1], w[0]]
            self.assertEqual(len(values), len(expected))
            for x, y in zip(values, expected):
                self.assertAlmostEqual(x, y, places=11)
            if name == "soft124":
                continue
            pair = d["candidate_minus"][name]
            for i, (x, y) in enumerate(zip(values, d["weighted"][3])):
                self.assertAlmostEqual(y - x, pair["delta"][i], places=11)
                self.assertLessEqual(*pair["ci95"][i])
        a, b, q = [d["candidate_minus"][k] for k in ("same124", "teach124", "round124")]
        def both(x):
            return x["delta"][2] < 0 and x["delta"][1] <= 0
        original = (a["delta"][0] < 0 and b["ci95"][0][1] < 0 and both(a) and both(b))
        added = all(x["ci95"][0][1] < 0 and x["delta"][0] < 0 and both(x) for x in (a, b, q))
        self.assertEqual(d["original"], original)
        self.assertEqual(d["passed"], added)
