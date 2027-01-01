import copy
import json
import math
import statistics
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def validate_projection(data):
    rows = data["projections"]
    if len(rows) != 96 or len({r[0] for r in rows}) != 96:
        raise ValueError("Expected 96 different projection names")
    by_center = {False: [], True: []}
    for name, n, center, ref, reg, drop in rows:
        if n < 1 or min(ref, reg) <= 0 or not math.isclose(drop, 1 - reg / ref, abs_tol=1e-12):
            raise ValueError("Invalid ratio")
        if name.endswith(".k_proj") != (center is False):
            raise ValueError("Center only when a bias is present")
        by_center[center].append(drop)
    return by_center


class MechanismTest(unittest.TestCase):
    def test_noise_gate(self):
        raw = load("projection-noise.json")
        blocks = validate_projection(raw)
        self.assertEqual([len(blocks[c]) for c in (False, True)], [18, 78])
        self.assertEqual([sum(x > 0 for x in blocks[c]) for c in (False, True)], [18, 47])
        self.assertAlmostEqual(100 * statistics.median(blocks[False]), 17.239862, places=5)
        self.assertAlmostEqual(100 * statistics.median(blocks[True]), .081629, places=5)
        d = blocks[True] + blocks[False]
        self.assertEqual(sum(x > 0 for x in d), raw["positive"])
        self.assertAlmostEqual(statistics.median(d), raw["median"])
        self.assertEqual(raw["threshold"], .05)
        self.assertEqual(raw["proceed"], raw["median"] >= raw["threshold"])
        self.assertFalse(raw["proceed"])

    def test_projection_input_checks(self):
        original = load("projection-noise.json")
        for i, value in [(0, original["projections"][1][0]), (2, True), (4, 0), (5, .99)]:
            raw = copy.deepcopy(original)
            raw["projections"][0][i] = value
            with self.assertRaises(ValueError):
                validate_projection(raw)

    def test_attention(self):
        data = load("mechanism99.json")["attention"]
        self.assertEqual(data["accounts"], 512)
        g = data["groups"]
        sub = [g[k] for k in ("encoder", "decoder", "cross")]
        self.assertEqual(g["all"]["lower_kl"], sum(x["lower_kl"] for x in sub))
        for k in ("control", "regularized", "delta"):
            for i, x in enumerate(g["all"][k]):
                self.assertAlmostEqual(x, statistics.mean(t[k][i] for t in sub))
        for block in g.values():
            for i, delta in enumerate(block["delta"]):
                self.assertAlmostEqual(delta, block["regularized"][i] - block["control"][i])
                self.assertLessEqual(*block["paired"][i])
        j = data["measures"].index("kl")
        self.assertLess(g["cross"]["paired"][j][1], 0)
        self.assertGreater(g["decoder"]["paired"][j][0], 0)
        self.assertEqual(g["all"]["lower_kl"], 10)

    def test_mixed_effects(self):
        mixed = load("mechanism99.json")["mixed"]
        self.assertEqual(mixed["columns"], ["fp_fp", "fp_q", "q_fp", "q_q"])
        for lang, tokens in (("en", 14770), ("zh", 9782)):
            group = mixed["check"][lang]
            self.assertEqual((group["segments"], group["tokens"]), (1024, tokens))
            for i, n in enumerate(group["errors"]):
                self.assertAlmostEqual(group["metrics"]["argmax_error"]["point"][i], n / tokens)
            for metric in group["metrics"].values():
                a, b, c, d = metric["point"]
                expected = dict(enc_fpdec=c-a, enc_qdec=d-b, dec_fpenc=b-a, dec_qenc=d-c,
                                joint=d-a, interaction=d-b-c+a)
                for key, delta in expected.items():
                    point, lo, hi = metric["paired"][key]
                    self.assertAlmostEqual(point, delta)
                    self.assertLessEqual(lo, hi)
        self.assertLess(mixed["check"]["en"]["metrics"]["nll"]["paired"]["interaction"][2], 0)


if __name__ == "__main__":
    unittest.main()
