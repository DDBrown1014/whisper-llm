import json
from pathlib import Path
import unittest

class SensitivityTotals(unittest.TestCase):
    def test_development_totals(self):
        root = Path(__file__).resolve().parents[1] / "results"
        scores = json.loads((root / "shared127.json").read_text("utf8"))
        extra = json.loads((root / "sensitivity127.json").read_text("utf8"))
        for k, i in (("shared_en", 2), ("dual_en", 1)):
            v = extra[k]
            c = v["difficult_fleurs"]
            base = scores["comparisons"][k + "_minus_single"]["delta_pp"][3]
            self.assertAlmostEqual(v["without_difficult_pp"], (sum(base[:6])-base[3])/5)
            self.assertAlmostEqual(v["difficult_share"], base[3]/(6*base[-1]))
            self.assertAlmostEqual(v["cell_share"], c["net"] * 25. / 3090. / 6. / base[-1])
            self.assertEqual(scores["edits"][1][3][i]-scores["edits"][1][3][0], c["net"])
            self.assertEqual(c["wins"]+c["losses"]+c["ties"], 149)
            self.assertEqual(c["improvement"]+c["regression"], c["mass"])
            self.assertEqual(c["regression"]-c["improvement"], c["net"])
            self.assertAlmostEqual(c["top_net_share"], c["top_net"]/c["net"])
            self.assertAlmostEqual(c["top_mass_share"], c["top_mass"]/c["mass"])
            self.assertLessEqual(c["top_net_bounds"][0], c["top_net"])
            self.assertGreaterEqual(c["top_net_bounds"][1], c["top_net"])
