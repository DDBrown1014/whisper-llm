import csv
import json
from pathlib import Path
import unittest

import numpy as np
from tools.shared_attention import CONDITIONS, STRATEGIES, SOURCES, PAIRS, WEIGHTS, decision


class ReplayTotals(unittest.TestCase):
    def test_counts_match_published_route(self):
        root = Path(__file__).resolve().parents[1] / "results"
        x = json.loads((root / "shared127.json").read_text(encoding="utf8"))
        board = json.loads((root / "board127.json").read_text(encoding="utf8"))
        self.assertEqual(x["protocol"], board["protocol"])
        self.assertEqual(x["sources"], [*SOURCES, "weighted"])
        self.assertEqual(x["conditions"], [*CONDITIONS, "mean"])
        self.assertEqual(x["strategies"], list(STRATEGIES))
        self.assertEqual((x["seed"], x["draws"]), (127041, 8000))
        self.assertEqual(x["rows"], [286, 149, 128])
        self.assertEqual(x["denominators"], [2221, 3090, 1232])
        self.assertEqual((x["batches"], x["single_reproduced"]), (54, 3378))
        self.assertLess(x["seconds_batches"] + 24.4, 6000)
        edits = np.array(x["edits"])
        self.assertEqual(edits.shape, (3, 6, 5))
        np.testing.assert_array_equal(edits[:, 0, 0], [341, 419, 235])
        rates = 100. * edits / np.array(x["denominators"])[:, None, None]
        rates = np.concatenate([rates, np.einsum("i,ijk->jk", WEIGHTS, rates)[None]])
        rates = np.concatenate([rates, rates.mean(1, keepdims=True)], axis=1)
        np.testing.assert_allclose(rates, x["pct"], rtol=0, atol=1e-10)
        with (root / "routes.csv").open(encoding="utf8") as f:
            prior = {r["condition"]: r for r in csv.DictReader(f) if r["model"] == "dual99_english"}
        for j, c in enumerate(CONDITIONS):
            r = prior[c]
            self.assertEqual(x["wrong"][j], int(r["wrong_lang"]))
            self.assertEqual(x["second_english"][j], int(r["second_encoder"]))
            self.assertEqual(x["caps"][j][1], int(r["length_cap"]))
            self.assertEqual(x["zero_edits"][j][1], int(r["zero_edit"]))
            self.assertAlmostEqual(rates[3, j, 0], float(r["baseline_pct"]), delta=5.1e-7)
            self.assertAlmostEqual(rates[3, j, 1], float(r["weighted_pct"]), delta=5.1e-7)
            for i, k in enumerate(SOURCES):
                self.assertEqual(edits[i, j, 1], int(r[k + "_edits"]))
        for i, j in PAIRS:
            a = x["comparisons"][STRATEGIES[i] + "_minus_" + STRATEGIES[j]]
            np.testing.assert_allclose(a["delta_pp"], rates[:, :, i] - rates[:, :, j],
                                       rtol=0, atol=1e-10)
            bounds = np.array(a["ci95_pp"])
            self.assertEqual(bounds.shape, (4, 7, 2))
            self.assertTrue((bounds[:, :, 1] >= bounds[:, :, 0]).all())
            np.testing.assert_array_equal(np.array([a[k] for k in ["wins", "ties", "losses"]]).sum(0),
                                          np.full(6, 563))
        self.assertEqual(x["decision"], decision(x, x["caps"], x["routes_equal"], board["time_pass"]))
