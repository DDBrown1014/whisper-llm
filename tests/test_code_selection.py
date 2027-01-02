"""Check the aggregate report and exercise position mapping on made-up matrices."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.code_selection import (plans135,choose_smallest,summary135,compare135,
                                  concentration135,contrasts135)


class CodeSelection(unittest.TestCase):
    def test_ranking(self):
        rng=np.random.default_rng(135)
        c=[rng.integers(-1,2,4500,dtype=np.int8) for _ in range(4)]
        g=[rng.standard_normal(len(x)) for x in c]
        arms,data=plans135(c,g,104,30,1234)
        expected=sorted((float(g[k][j])*(new-int(a)),k,j,new) for k,status in enumerate(c)
                         for j,a in enumerate(status) for new in (-1,0,1) if abs(new-int(a))==1)
        assert [x[1:] for x in expected[:104]]==arms['G']
        assert choose_smallest(np.array([3,2,3,2,2,2,1]),4).tolist()==[6,1,3,4]
        assert plans135(c,g,104,30,1234)[0]==arms
        assert all(t<0 for t in (data['proxies']['G'],data['proxies']['Gsmall']))
        assert data['concentration']['G']['layers']==4
        raw=np.ones((2,6,3,768,3))
        raw[:,1,...,0]*=.99
        output=summary135(raw)
        assert output['passed'] and np.allclose(output['ci'][0],[-.01,-.01])
        raw[:,1,0,:,0]=1.0001
        output=summary135(raw)
        assert not output['passed'] and not output['checks']['groups']

    def test_cross_check(self):
        x=[np.zeros(12,np.int8)]
        g=[np.ones(12)]
        r=[np.arange(12)]
        a={'G':[(0,0,-1),(0,2,-1),(0,5,-1)]}
        b={'G':[(0,0,1),(0,2,-1),(0,10,-1)]}
        v=compare135([(x,g,a,[(3,4)]),(x,r,b,[(3,4)])])
        assert v['intersection']['G']==dict(common=2,agree=1)
        f=v['folds'][0]['G']
        assert f['proxy']==-3 and f['other']==-7 and f['signed_ratio']==7/3
        assert f['rows']['peak']==2 and f['cols']['peak']==1 and f['rows']['fraction']==.5
        assert v['folds'][1]['G']['cols']['peak']==2

    def test_concentration(self):
        u=concentration135([(0,0,1),(1,0,-1),(1,128,0),(1,1,0)],[(100,128),(100,128)])
        assert u['cols']==dict(total=256,count=2,used=3,top=3)
        assert u['rows']==dict(total=200,count=2,used=3,top=3)
        assert u['residues'][:2]==[3,1]
        self.assertEqual(u['peak_rows']['numerator'],2)
        self.assertEqual(u['peak_cols']['numerator'],2)

    def test_rejects_invalid_or_unmatched_plans(self):
        with self.assertRaises(AssertionError):
            plans135([np.zeros(50)], [np.zeros(50)],8,4,5)
        with self.assertRaises(AssertionError):
            plans135([np.ones(100)], [np.ones(100)],5,1,3)
        with self.assertRaises(AssertionError):
            plans135([np.zeros(100)], [np.full(100,np.nan)],5,1,3)

    def test_published(self):
        a,b,c=[json.loads((ROOT/'results'/('codes135'+x+'.json')).read_bytes()) for x in ('a','b','c')]
        self.assertTrue(a['reference'] and a['restored'] and a['disjoint'])
        self.assertTrue(b['original_match'] and c['replay'])
        self.assertEqual(a['turns'],[6647,1662])
        self.assertEqual((a['n_codes'],a['projections']),(44040192,96))
        rate=[]
        for row in a['table']:
            np.testing.assert_allclose(np.mean(row['halves'],0),row['means'])
            np.testing.assert_allclose(np.array(row['halves'])@np.array([.25,.25,.5]),row['losses_by_half'])
            self.assertAlmostEqual(np.mean(row['losses_by_half']),row['weighted'])
            self.assertEqual(row['tokens'],[15161,97213,42754])
            rate.append(row['weighted'])
        np.testing.assert_allclose(contrasts135(np.array(rate)),a['delta'])
        np.testing.assert_allclose(np.mean(a['fold_deltas'],0),a['delta'])
        self.assertFalse(a['passed'])
        self.assertFalse(any(a['checks'].values()))
        self.assertGreater(a['ci'][0][0],0)
        self.assertGreater(a['ci'][3][0],0)
        self.assertGreater(a['delta'][0],0)
        self.assertEqual(b['passed'],all(x['G']['signed_ratio']<.1 for x in b['folds']))
        self.assertEqual(c['passed'],all(2*x['G']['cols']['top']>=6647 for x in c['folds']))
        self.assertLess(a['elapsed']+b['elapsed']+c['elapsed']+35.696,3600)
        for f in range(2):
            for name in ('G','R','N','Gsmall','Rsmall'):
                n=6647 if not name.endswith('small') else 1662
                a1,b1,c1=a['folds'][f],b['folds'][f][name],c['folds'][f][name]
                self.assertEqual(c1['n'],n)
                self.assertEqual(b1['n'],n)
                self.assertAlmostEqual(b1['proxy'],a1['proxies'][name])
                self.assertAlmostEqual(b1['other']/b1['proxy'],b1['signed_ratio'])
                self.assertEqual(len(c1['residues']),128)
                self.assertEqual(sum(c1['residues']),n)
                for axis in ('rows','cols'):
                    entry=c1[axis]
                    self.assertEqual(entry['count'],entry['total']//100)
                    self.assertEqual(entry['used'],b1[axis]['used'])
                    self.assertTrue(0<entry['top']<=n)
                    p=c1['peak_'+axis]
                    self.assertAlmostEqual(p['numerator']/p['denominator'],b1[axis]['fraction'])
                if name.startswith('G'):
                    x=a1['concentration'][name]
                    self.assertEqual(len(x['per_layer']),96)
                    self.assertEqual(sum(x['per_layer']),n)
                    self.assertEqual(sum(x['transitions']),n)
                    self.assertEqual(max(x['per_layer']),x['max_layer'])
                    self.assertEqual(sum(sorted(x['per_layer'])[-2:]),x['top_two'])
                hit=b['intersection'][name]
                self.assertTrue(0<=hit['agree']<=hit['common']<=n)
