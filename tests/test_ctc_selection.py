import json
from pathlib import Path
import unittest

import numpy as np
from tools import ctc_selection as c


class Rerank(unittest.TestCase):

    def test_ctc_boundary_and_digits(self):
        self.assertEqual(c.norm("  HeLLo?   I'Am! ４２ "), "hello i'am 42")
        self.assertEqual(c.frames(c.label("FOOD")), 5)
        self.assertEqual(c.minpaths([0, 1, 1, 0, 1, 2]), [1, 1, 2])
        self.assertAlmostEqual(c.exhaustive(np.log(np.full((3, 2), .5)), [1, 1]), np.log(.125))
        self.assertAlmostEqual(c.exhaustive(np.log(np.full((3, 2), .5)), []), np.log(.125))

    def test_weight_and_blocked_beams(self):
        for w in c.WEIGHTS:
            self.assertEqual(c.rank([-4,-5,-6,-7], [4]*4, [-20,-8,-1,-1], [1,1,0,0], w), int(w > 1/12))
            self.assertEqual(c.rank([-4,-5,-6,-7], [4]*4, [-20,-8,-1,-1], [0,1,1,1], w), 0)
        self.assertEqual(c.rank([-4,-5,-6,-7], [4]*4, [0,-np.inf,11,-np.inf], [1,0,1,0], .3), 2)
        self.assertEqual(c.rank([-4,-5,-6,-7], [4]*4, [-np.inf]*4, [0]*4, .3), 0)
        self.assertEqual(c.rank([-4,-5,-6,-7], [4]*4, [-np.inf]*4, [0]*4, 0), 0)
        # Different candidate lengths. Normalize the new term using the original length.
        self.assertEqual(c.rank([-1,-2,-4,-5], [1,2,1,1], [-1,0,-1,-1], [1]*4, .13), 1)
        self.assertEqual(c.rank([-3,-4,-6,-7], [2]*4, [-2,-1,-5,-6], [1]*4, 1.), 0)

    def test_edit_ties(self):
        self.assertEqual(c.edit_parts("a b".split(), "b c".split()), [2,2,0,0])
        self.assertEqual(c.edit_parts(["x","y","m"], ["x","m"]), [1,0,1,0])
        self.assertEqual(c.edit_parts(["a"], []), [1,0,1,0])
        self.assertEqual(c.edit_parts([], ["a"]), [1,0,0,1])

    def test_paired_threshold_and_truncation(self):
        self.assertTrue(c.report([[1000,4,1,0,0,0]]*4,.1,100)['passed'])
        for row in [[1001,4,1,0,0,0], [1000,4,1,0,0,1], [20,2,2,1,0,0]]:
            self.assertFalse(c.report([row]*4,.1,100)['passed'])
        a=c.report([[10,4,1,0,0,0], [5,1,3,0,0,0]],.03,400)
        self.assertAlmostEqual(a["delta_pp"], -100/15)
        self.assertFalse(a["passed"])
        self.assertEqual([a["wins"],a["losses"]],[1,1])

    def test_constraints(self):
        self.assertEqual(c.eligible(["a","b","c","４"], [True]*4, 8), [False]*4)
        self.assertEqual(c.eligible(["a","", "food","b"], [1,1,1,0], 4), [True,True,False,False])
        with self.assertRaises(ValueError):
            c.rank([-8,-3,-2,-1], [4]*4, [0]*4, [True]*4, 0.)
        for x in [[10,1,0,1,0,0], [0,1,2,0,0,0], [10,1,1,1,0,2]]:
            with self.assertRaises(ValueError):
                c.report([x]*3, .1, 12)

    def test_published_counts(self):
        p = Path(__file__).resolve().parents[1] / "results" / "ctc128.json"
        a = json.loads(p.read_text("utf8"))
        self.assertEqual(a["params"], (512+1)*128+(128+1)*40)
        self.assertEqual(a["steps"], 10*((sum(a["groups"].values())+47)//48))
        self.assertEqual(len(a["loss"]), 10)
        self.assertEqual(tuple(x["weight"] for x in a["fit"]), c.WEIGHTS)
        best = min(a["fit"], key=lambda x: (x["parts"][1][0], x["weight"]))
        self.assertEqual(best["weight"], a["chosen"])
        self.assertEqual(a["chosen"], a["check"]["weight"])
        self.assertTrue(a["frozen"] and a["baseline_reproduced"])
        for rows, key, expected in ((a["fit"],"ceiling",512), ([a["check"]],"check_ceiling",2048)):
            r = a[key]
            x, y, z = r["edits"]
            self.assertEqual(r["n"], expected)
            self.assertLessEqual(y,z)
            self.assertLessEqual(z,x)
            self.assertAlmostEqual(100*(x-z)/r["units"], r["pp_possible"])
            self.assertEqual(100*(x-z) >= r["units"], r["proceed"])
            for q in rows:
                self.assertEqual(q["parts"][0][0], x)
                self.assertGreaterEqual(q["parts"][1][0], z)
                for b in q["parts"]:
                    self.assertEqual(b[0], sum(b[1:]))
                d = q["tally"]
                self.assertEqual(expected, d["changed"]+d["unchanged"])
                self.assertEqual(d["changed"], sum(d[k] for k in (
                    "same_edits_changed","fix","break_exact","better_still_wrong","worse_already_wrong")))
        v = a["check"]
        t = v["tally"]
        self.assertEqual(v["wins"], t["fix"]+t["better_still_wrong"])
        self.assertEqual(v["losses"], t["break_exact"]+t["worse_already_wrong"])
        self.assertEqual(v["ties"], t["unchanged"]+t["same_edits_changed"])
        self.assertEqual(v["exact"][1]-v["exact"][0], t["fix"]-t["break_exact"])
        self.assertEqual(v["hit"], [0,0])
        self.assertEqual(v["edits"][:2],[item[0] for item in v["parts"]])
        np.testing.assert_allclose(v["rates"], 100*np.array(v["edits"])/v["units"])
        self.assertAlmostEqual(v["delta_pp"], v["rates"][1]-v["rates"][0])
        passed = v["delta_pp"] <= -.30 and v["ci95_pp"][1] < 0 and v["hit"][1] <= v["hit"][0]
        self.assertEqual(passed, v["passed"])
        self.assertEqual(passed, a["passed"])
        self.assertEqual((3*v["units"]+999)//1000 - (v["edits"][0]-v["edits"][1]), 8)
