from pathlib import Path
import sys
import unittest
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.speech_contrasts import MODELS, CONTRASTS, differences, verdict


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


class FixedSpeech(unittest.TestCase):
    def test_primary(self):
        d = load("speech115d")
        f = load("speech115f")
        self.assertEqual(d["models"], list(MODELS))
        self.assertEqual(d["contrasts"], list(CONTRASTS))
        self.assertEqual(d["packs"]*64, 4096*6)
        self.assertLess(sum(map(sum, d["task_s_tw_en"])) + 420 + f["elapsed"], 21600)
        for tag, groups, n in [("tw_date", 131, 109998), ("tw_url", 1987, 109998),
                               ("en_account", 2048, 20606)]:
            v = d[tag]["full"]
            self.assertEqual((v["n"], v["units"], v["groups"]), (2048, n, groups))
            self.assertEqual(len(v["edits"]), 6)
            np.testing.assert_allclose(v["rate_pct"], np.array(v["edits"])*100/n)
            np.testing.assert_allclose(v["delta_pp"], differences(v["edits"])*100/n)
            good, bad = (d[tag][k] for k in ("correct", "excluded"))
            for k in ("edits", "units", "n", "caps", "wrong", "exact"):
                np.testing.assert_array_equal(v[k], np.asarray(good[k])+(0 if bad is None else bad[k]))
            c = d[tag]["contribution_pp"]
            np.testing.assert_allclose(np.add(c["same"], c["excluded"]), v["delta_pp"], atol=1e-11)
        self.assertEqual(d["tw_date"]["full"]["edits"], d["tw_url"]["full"]["edits"])
        self.assertEqual(d["en_account"]["excluded"]["n"], 12)
        self.assertEqual(d["en_account"]["excluded"]["units"], 66)
        for k, key in [("full", "verdict"), ("correct", "conditional")]:
            self.assertEqual(verdict(d["tw_date"][k], d["en_account"][k]), d[key])
        self.assertTrue(d["verdict"]["reproduced"])
        self.assertEqual(d["verdict"]["english_error"], "uncertain")
        self.assertEqual(d["separate_date"]["91"]["units"], 4821)
        self.assertEqual(d["separate_date"]["73"]["units"], 3872)

    def test_routing(self):
        d, f = load("speech115d"), load("speech115f")
        self.assertEqual(f["models"], d["models"])
        self.assertEqual(f["contrasts"], d["contrasts"])
        self.assertEqual(f["matched_total"], 192)
        self.assertTrue(f["reference_matches"] and f["auto_tally_reproduced"])
        self.assertEqual(sum(f["en_account"]["misroutes"]), 57)
        for tag in ("tw_date", "tw_url", "en_account"):
            a, z, k = d[tag]["full"], f[tag], f[tag]["forced"]
            self.assertEqual(z["misroutes"], a["wrong"])
            np.testing.assert_array_equal(np.add(z["auto_minus_forced_edits"], k["edits"]), a["edits"])
            np.testing.assert_allclose(np.add(z["contribution_pp"], k["delta_pp"]), a["delta_pp"], atol=1e-11)
            np.testing.assert_allclose(differences(z["auto_minus_forced_edits"])*100/a["units"],
                                       z["contribution_pp"], atol=1e-11)
            self.assertTrue(np.all(np.add(z["forced_fewer"], z["forced_more"]) <= np.array(z["misroutes"])))
        self.assertEqual(f["tw_date"]["misroutes"], [0]*6)
        self.assertEqual(f["en_account"]["auto_minus_forced_edits"][1], 11)
