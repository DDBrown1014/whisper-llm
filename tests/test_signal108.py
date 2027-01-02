"""Only public training-source aggregates. No audio or private network state."""
import json
import math
import statistics
import unittest
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def read(k):
    return json.loads((R/(k+".json")).read_text(encoding="utf-8"))


class TestForwardExperiments(unittest.TestCase):
    def close(self, values, expected):
        self.assertEqual(len(values),len(expected))
        for a,b in zip(values,expected):
            self.assertAlmostEqual(a,b,places=10)

    def check_rows(self, row, lang, k):
        self.assertEqual(row['segments'],1024)
        self.assertEqual(row['units'],{'en':14770,'zh':9782}[lang])
        self.assertEqual(row['accounts'],{'en':1024,'zh':153}[lang])
        self.assertEqual(len(row['ci']),k)
        self.assertEqual(len(row['better']),k)
        for (a,b),v,n in zip(row['ci'],row['paired'],row['better']):
            self.assertLessEqual(a,v)
            self.assertLessEqual(v,b)
            self.assertTrue(0<=n<=row['segments'])

    def test_seven_modes(self):
        d=read('activation107')
        self.assertEqual(d['draws'],8000)
        self.assertEqual(d['modes'],['floor','half','center','free','enc','dec','reverse'])
        self.assertTrue(d['matched_batches'])
        for name in ('main','bs8'):
            for lang,g in d[name].items():
                self.check_rows(g,lang,6)
                self.assertEqual(g['miss'][0],{'en':2156,'zh':156}[lang])
                y=g['segment_ce']
                self.assertEqual(len(y),7)
                self.close(g['paired'],[v-y[0] for v in y[1:]])
                self.assertLess(g['ci'][0][1],0)
                self.assertGreater(g['ci'][-1][0],0)
                self.assertLess(g['miss'][1],g['miss'][0])
                self.assertGreater(g['miss'][-1],g['miss'][0])
        self.assertTrue(d['initial'] and d['reverse'])

    def test_reverse_and_boundaries(self):
        for x in [j/1000 for j in range(-9000,9001)]:
            q=min(7,max(-7,math.floor(x)))
            c=min(7,max(-7,x-.5))
            self.assertLessEqual(abs(c-q),.5)
            self.assertAlmostEqual(abs((q+.5*(c-q))-c),.5*abs(c-q))
            self.assertAlmostEqual(abs((q-.5*(c-q))-c),1.5*abs(c-q))

    def test_centroid(self):
        r=read('residual107')
        shift=read('shift108')
        for lang,table in r.items():
            self.assertEqual(len(table),96)
            self.assertEqual(sum(k.startswith('model.encoder.') for k in table),36)
            self.assertEqual(set(table),set(shift[lang]))
            for n,mean,mag,total,full,full_mag in table.values():
                self.assertTrue(0<n<=total)
                self.assertTrue(abs(mean)<=mag<=.5)
                self.assertTrue(abs(full)<=full_mag<=.5)
            self.assertLess(max(abs(v[1]) for v in table.values()),.0035)
            self.assertLess(max(abs(v[4]) for v in table.values()),.0134)
            self.assertAlmostEqual(statistics.median(shift[lang].values()),
                                   dict(en=.006986,zh=.007801)[lang],places=6)

    def test_teacher_direction(self):
        d=read('direction108')
        self.assertEqual(d['modes'],['base','teacher','opposite','random','inverse'])
        self.assertEqual(d['rho'],.02)
        self.assertTrue(0<=max(d['maxima'])<1e-6)
        self.assertEqual(d['draws'],8000)
        a=read('activation107')['bs8']
        for lang,g in d['groups'].items():
            self.check_rows(g,lang,6)
            y=g['segment_ce']
            self.assertEqual(y[0],a[lang]['segment_ce'][0])
            self.assertEqual(g['misses'][0],a[lang]['miss'][0])
            self.close(g['paired'],[v-y[0] for v in y[1:]]+
                       [y[1]-(y[3]+y[4])/2,y[1]-y[2]])
        en=d['groups']['en']
        tw=d['groups']['zh']
        self.assertLess(max(en['ci'][i][1] for i in (0,4)),0)
        self.assertEqual(en['misses'][1]-en['misses'][0],-24)
        self.assertGreater(tw['paired'][0],0)
        self.assertEqual(tw['misses'][1]-tw['misses'][0],25)
        self.assertFalse(d['passed'])

    def test_exchange_cost(self):
        d=read('direction108')
        self.assertEqual(sum(v['all']['rows'] for v in d['widths'].values()),67584)
        for width,x in d['widths'].items():
            self.assertEqual(x['moved']['rows'],x['all']['rows'])
            for part in x.values():
                for v in part['percentiles']:
                    self.assertEqual(v,sorted(v))
                    self.assertEqual(len(v),5)
            count,parallel,off,ratio=x['moved']['percentiles']
            self.assertEqual(count[2],3 if width=='512' else 9)
            self.assertGreaterEqual(parallel[0],.02)
            self.assertTrue(.12<off[2]<.15)
            self.assertTrue(5<ratio[2]<6)
            self.assertAlmostEqual(x['all']['percentiles'][2][2],.512,places=3)
