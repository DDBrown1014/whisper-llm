import json
from pathlib import Path
import unittest


class DesktopDemo(unittest.TestCase):
    def test_published_coverage(self):
        d=json.loads((Path(__file__).resolve().parents[1]/"results"/"integration132.json").read_text("utf8"))
        self.assertEqual([d['edition'],d['speech'],d['projections'],d['padding']],['132B',143,96,48])
        self.assertEqual(d['sanity_pairs']*5,d['generations'])
        self.assertEqual(d['gate'],['confirm','both'])
        self.assertEqual(d['failed_first_build'],2*2)
        self.assertEqual(d['negative_repeat'],d['negative'])
        self.assertEqual(d['blocked'],d['invalid_total'])
        self.assertEqual(d['blocked'],2*5)
        self.assertEqual(d['guards'],12*2*9)
        self.assertEqual(d['clarifications'],12*2*6*2)
        self.assertEqual(d['audio'],2*12)
        self.assertTrue(d['base_129_retained'] and d['simulated_capture_failure'])
        self.assertFalse(any(d[k] for k in ('mic','speaker','fpga')))
