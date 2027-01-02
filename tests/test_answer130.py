import json
from pathlib import Path
import unittest

class AuditResult(unittest.TestCase):
    def test_totals(self):
        path=Path(__file__).resolve().parents[1]/"results"/"route130.json"
        r=json.loads(path.read_text("utf8"))
        self.assertEqual(r["controls"], 2*2*4*3)
        g=r["groups"]
        for label,v in g.items():
            n=96 if label=="all" else 48
            self.assertEqual(v["caps"], [0,0])
            self.assertEqual(v["wrong_language"], 0)
            for i in (0,1):
                p,m=v["positive"][i],v["negative"][i]
                self.assertEqual(sum(p),n)
                self.assertEqual(sum(m),n*3//2)
                self.assertEqual(p[:2], [v["correct"]["counts"][i],v["incorrect"]["counts"][i]])
                self.assertEqual(m[1],v["unsupported"]["counts"][i])
                self.assertEqual(m[1],v["close"]["counts"][i]+sum(b["counts"][i] for b in v["extra"].values()))
                self.assertEqual(m[1]+p[1],v["all_wrong"]["counts"][i])
                self.assertLessEqual(p[0],v["eligible"][i])
                self.assertLessEqual(v["eligible"][i],v["matched"][i])
            for name in ("correct","incorrect","unsupported","close","all_wrong"):
                f=v[name]
                diff=f["counts"][1]-f["counts"][0]
                self.assertEqual(diff,f["gained"]-f["lost"])
                self.assertAlmostEqual(f["delta_pp"],100*diff/f["n"])
            for key in ("positive","negative"):
                for i in [0,1]:
                    z=[a+b for a,b in zip(g["tw"][key][i],g["en"][key][i])]
                    self.assertEqual(z,g["all"][key][i])
        q=g["all"]
        u=r["manual_review"]
        for j in (0,1):
            self.assertEqual(q["all_wrong"]["counts"][j],
                 sum(u[x][j] for x in ("support_missing","unrelated_topic","only_partial","unresolved")))
        self.assertEqual(u["unique_releases"],q["all_wrong"]["counts"][0]+q["all_wrong"]["gained"])
        self.assertEqual(q["positive"][1][0]-q["positive"][0][0],3)
        self.assertEqual(q["negative"][1][1]-q["negative"][0][1],1)
        self.assertFalse(r["retain"])
