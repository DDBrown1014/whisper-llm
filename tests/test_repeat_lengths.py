from pathlib import Path
import json
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.repetition import repetition
from tools.speech_contrasts import differences


class Repeats(unittest.TestCase):
    def test_edge(self):
        self.assertEqual(repetition('')['anywhere'],[0,0])
        self.assertEqual(repetition([2,4]*2)['suffix'],[0,0])
        self.assertEqual(repetition('abc123123123')['suffix'],[9,3])
        self.assertEqual(repetition('abc123123123!')['suffix'],[0,0])
        self.assertEqual(repetition('abc123123123!')['anywhere'],[9,3])
        self.assertEqual(repetition([3]*6)['suffix'],[6,1])
        self.assertEqual(repetition(list(range(33))*3)['anywhere'],[0,0])
        self.assertEqual(repetition(list(range(32))*3)['anywhere'],[96,32])

    def test_complete_repeats_only(self):
        self.assertEqual(repetition([3,5]*8+[3])['suffix'],[16,2])
        self.assertEqual(repetition([2,3,4]*8+[2]+[40]*5)['anywhere'],[24,3])
        self.assertEqual(repetition([2,3,4]*8+[2]+[40]*5)['suffix'],[5,1])

    def test_partition(self):
        r=json.loads((ROOT/'results'/'speech115d.json').read_bytes())
        a,b,c=r['tw_date']['full'],r['separate_date']['91'],r['separate_date']['73']
        self.assertEqual((a['units']-b['units'],a['n']-b['n']),(105177,1957))
        self.assertEqual(sum(a['caps']),3)
        self.assertEqual(sum(b['caps']),0)
        for x,n,pair in ((np.subtract(a['edits'],b['edits']),a['units']-b['units'],[-2.014,-1.551]),
                         (b['edits'],b['units'],[-1.255,-.788]),
                         (c['edits'],c['units'],[-1.459,-.452])):
            self.assertEqual(np.round(differences(x)[[2,7]]*100/n,3).tolist(),pair)
