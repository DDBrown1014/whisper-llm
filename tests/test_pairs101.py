"""Recompute development scores and counts from released aggregates."""
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / 'results'


def read(name):
    return json.loads((ROOT / (name + '.json')).read_text(encoding='utf8'))


def score(edits):
    a, b, c = [100 * v / n for v, n in zip(edits, (2221, 3090, 1232))]
    return [a, b, c, (2*a + b + c)/4]


class PairedResults(unittest.TestCase):
    def setUp(self):
        self.report = read('paired101')
        self.models = {m['model']:m for m in self.report['models']}

    def near(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=10)

    def test_training_operation(self):
        self.assertEqual(set(self.models), {'refa101', 'refb101', 'sama101', 'samb101'})
        for m in self.models.values():
            self.assertEqual(m['units'], [2221,3090,1232])
            self.near(score(m['edits']), m['rates'])
            self.assertEqual(m['cpu_checks'], [96,675840,14336])
            self.assertEqual(m['caps'], 0)
            d = m['diag']
            self.assertEqual(d['n'], 13)
            if m['model'].startswith('ref'):
                self.assertEqual(d['rises'], 0)
                for key in ('changes','affected_layers','relative_grad','loss_change'):
                    self.assertEqual(d[key], [0]*3)
            else:
                self.assertEqual(d['rises'], d['n'])
                self.assertGreater(min(d['changes']), 0)
                self.assertGreater(min(d['loss_change']), 0)
        for pair in self.report['pairs']:
            a, b = (self.models[pair[k]] for k in ('model','vs'))
            for k in ('seed', 'gpu', 'torch'):
                self.assertEqual(a[k], b[k])
            self.assertEqual(a['diag']['initial'], b['diag']['initial'])

    def test_comparisons(self):
        by_name = {k:m['rates'] for k,m in self.models.items()}
        by_name['othercv143'] = score([341,419,235])
        for p in self.report['pairs'] + self.report['baseline']:
            a, b = (by_name[p[k]] for k in ('model','vs'))
            self.near([x-y for x,y in zip(a,b)], p['delta_pp'])
            self.assertEqual(p['wins'] + p['losses'] + p['ties'], 563)
            for lo, hi in p['ci95_pp']:
                self.assertLess(lo, hi)
        self.assertEqual(len(self.report['pairs']), 2)
        self.assertEqual(len(self.report['baseline']), 4)

    def test_two_runs_per_recording(self):
        j = self.report['joint']
        self.assertEqual(j['units'], [4442,6180,2464])
        self.assertEqual(j['wins'] + j['ties'] + j['losses'], j['segments'])
        self.assertEqual(j['segments'], 563)
        self.assertEqual(j['draws'], 8000)
        self.near([sum(row)/2 for row in zip(*(v['delta_pp'] for v in self.report['pairs']))],
                  j['delta_pp'])
        self.assertEqual(j['delta_pp'][0], 0)
        self.assertLess(j['ci95_pp'][-1][0], 0)
        self.assertGreater(j['ci95_pp'][-1][1], 0)
        self.assertTrue(all(p['delta_pp'][-1] > 0 for p in self.report['pairs']))
        self.assertFalse(self.report['passed_both'])
        primary = self.models['sama101']
        self.assertGreater(primary['lid_errors'], 1)
        self.assertFalse(self.report['primary'])
        self.assertFalse(self.report['advance'])

    def test_switches(self):
        gates = read('gates106')
        for row in read('switch106'):
            g = gates[{106091:'cnew',964137:'cold'}[row['seed']]]
            self.assertEqual(row['n'], 128)
            self.assertTrue(row['same_draw_order'])
            self.assertEqual(row['same_saturation'], 0)
            self.assertEqual(row['same_loss'], 0)
            for rule, key in [('mask', 'after'), ('no_mask', 'before')]:
                t = row[rule]
                (n00,n01),(n10,n11) = t['counts']
                self.assertEqual(n00+n01+n10+n11, 128)
                self.assertEqual(n10+n11, g['initial'][key]['n'])
                self.assertEqual(n01+n11, g[key]['n'])
                changes = [0,0]
                for pair in t['switches']:
                    selected = []
                    for share, norm, cosine in pair:
                        self.assertTrue(0 <= share <= 1 and norm > 0 and -1 <= cosine <= 1)
                        selected.append(share >= .90 and cosine >= .95)
                    self.assertNotEqual(*selected)
                    changes[int(selected[0])] += 1
                self.assertEqual(changes, [n01,n10])
