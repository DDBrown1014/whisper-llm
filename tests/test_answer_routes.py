import unittest
from tools import answer_routes as a


def examples():
    rows = []
    for name in a.LANGS:
        for b in a.BLOCKS:
            for i in range(48 if b in ("support","close") else 12):
                r=dict(lang=name, detected=name, block=b, topic=i//4 if b in ("support","close") else None, units=8)
                r["results"]=[dict(state="skip",edits=2,cap=False,blank=False,matched=False,eligible=False)
                              for _ in range(2)]
                rows.append(r)
    return rows


class SystemAudit(unittest.TestCase):
    def test_criteria_and_wrong_releases(self):
        rows=examples()
        for r in rows[120:122]:
            r["results"][1].update(state="correct",matched=True,eligible=True)
        self.assertTrue(a.compare(rows,160)["retain"])
        rows[124]["results"][1]["state"]="wrong"
        self.assertFalse(a.compare(rows,160)["retain"])
        rows[124]["results"][1]["state"]="confirm"
        rows[172]["results"][1]["state"]="wrong"
        self.assertFalse(a.compare(rows,160)["retain"])
        rows[173]["results"][0]["state"]="wrong"
        y=a.compare(rows,160)
        self.assertTrue(y["retain"])
        self.assertEqual(y["groups"]["en"]["negative"][1], [0,1,0,71])
        self.assertEqual(y["groups"]["en"]["positive"][1], [2,0,1,45])
        q=y["groups"]["all"]["unsupported"]
        self.assertEqual([q["gained"],q["lost"]],[1,1])

    def test_locked_language_and_rejected_inputs(self):
        rows=examples()
        rows[0]["results"][1]["edits"]=1
        with self.assertRaises(ValueError):
            a.compare(rows,4)
        rows[0]["detected"]="en"
        self.assertEqual(a.compare(rows,4)["groups"]["tw"]["wrong_language"],1)
        for i,update in [(120,dict(state="wrong",cap=True)),(180,dict(matched=True)),
                         (120,dict(state="correct")), (120,dict(edits=-1))]:
            x=examples()
            x[i]["results"][1].update(update)
            with self.assertRaises(ValueError):
                a.compare(x,4)

    def test_clusters_and_unsupported(self):
        rows=examples()
        for r in rows[120:168]:
            r["results"][1].update(state="correct",matched=True,eligible=True)
        for r in rows[168:216]:
            r["results"][1]["state"]="wrong"
        summary=a.compare(rows,64)["groups"]
        self.assertEqual(summary["all"]["close"]["ci95_pp"],[50.,50.])
        self.assertEqual(summary["en"]["correct"]["ci95_pp"],[100.,100.])
        self.assertNotIn("ci95_pp", summary["all"]["unsupported"])
        with self.assertRaises(ValueError):
            a.compare(rows[:-1],4)
        rows[0]["topic"]=4
        with self.assertRaises(ValueError):
            a.compare(rows,4)
