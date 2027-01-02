"""Check development compatibility and full vs sampled projection comparisons."""
import json
import math
from pathlib import Path
import unittest


def read_cross():
    return json.loads((Path(__file__).resolve().parents[1] / "results" / "cross115.json").read_text(encoding="utf8"))


class Cross115(unittest.TestCase):
    def test_compatibility(self):
        r = read_cross()["dev"]
        self.assertEqual(r["protocol"], 8300329712)
        self.assertEqual(r["versions"][0], "2.2.1+cu121")
        for code, nxt in [("tw", ("twdev", "twreserve")), ("en", ("endev", "reserve_en")), ("cv", ("cvdev",))]:
            s = [sum(x) for x in zip(*(r["parts"][g] for g in nxt))]
            self.assertEqual(r["sources"][code], s)
        n = sum(a[0] for a in r["sources"].values())
        same = sum(a[4] for a in r["sources"].values())
        self.assertEqual((n, same, r["same"]), (563, 400, 400))
        self.assertEqual(math.ceil(.97 * n), 547)
        within = [100 * abs(a - b) / den <= .3 and changed == 0
                  for _, den, a, b, _, changed in r["sources"].values()]
        self.assertFalse(any(within))
        groups = [100 * abs(a - b) / den <= .3 and changed == 0
                  for _, den, a, b, _, changed in r["parts"].values()]
        self.assertEqual(sum(groups), 2)
        self.assertEqual(r["passed"], all(within + groups) and same >= n * .97)

    def test_synthetic(self):
        r = read_cross()
        self.assertEqual(r["protocol"], 8300619690)
        self.assertEqual(set(r["cases"]), {"generated", "fixed"})
        for case in r["cases"].values():
            self.assertTrue(case["identical"])
            self.assertEqual(case["remote"], [96, 96])
        for kind, case in {**r["cases"], "local": r["local"]}.items():
            with self.subTest(kind=kind):
                self.assertEqual(len(case["sig"]), 96)
                same = [sum(x) for x in zip(*case["sig"])]
                self.assertEqual(same, case["same"])
                self.assertEqual(same[1], 5)
                self.assertEqual([i for i, a in enumerate(case["sig"]) if a[1]], list(range(36, 41)))
                self.assertEqual([list(x).index(0) for x in zip(*case["sig"])], case["first"])
                self.assertEqual(case["first"], [0, 0])
                self.assertTrue(case["start"][0].endswith("layers.0.self_attn.q_proj"))
                for key, value in case["checks"].items():
                    self.assertEqual(value, kind == "fixed" and key in {"mel", "conv1", "conv2", "encoder_ln0"})
                self.assertEqual(case["draws"], 4096 * 96)
                self.assertEqual(case["changed"], sum(a[1] for a in case["counts"]))
                self.assertEqual(case["changed"], dict(generated=51119, fixed=54161, local=55458)[kind])
                self.assertEqual(case["counts"][0][1], 0)  # Sparse differences can evade a sample.
                self.assertEqual(len(case["counts"]), len(case["relative"]))
                for (fv, fq), (a, b, peak, big), (med, top) in zip(
                    case["sig"], case["counts"], case["relative"], strict=True
                ):
                    self.assertTrue(0 <= big <= b <= a <= 4096)
                    self.assertTrue(0 <= med <= top <= 2)
                    self.assertEqual(peak == 0, a == 0)
                    if fv:
                        self.assertTrue(fq and a == 0)
                    if fq:
                        self.assertEqual(b, 0)
