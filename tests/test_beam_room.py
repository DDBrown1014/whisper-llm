from pathlib import Path
import sys
import json
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.beam_room import analyze_beams, summarize_beams, teacher_stats


class BeamRoom(unittest.TestCase):
    def test_synthetic(self):
        z=analyze_beams(['ab','a','c','a'],2,[0,1,2,1],np.log([.35,.25,.20,.20]),[True]*4)
        assert z['edits']==[0,0,1,0] and z['unique']==3 and np.isclose(z['p'],.45)
        assert np.isclose(z['variance'],.45*.25+.2-(.45*.5+.2)**2)
        assert np.isclose(z['order'],2/3)
        a=analyze_beams(['a']*4,1,[0]*4,[-2,-4,-5,-6],[True,False,True,True])
        assert a['variance']==0 and a['order'] is None and a['caps']==[0,1,1]
        b=analyze_beams(['a','b','c','d'],100,[1,0,1,1],[-1,-1,-1,-1],[True]*4)
        assert b['order']==.5 and b['variance']>0 and b['p']==.25
        ex={k:[b]*20 for k in ('tw','iv','en','cv','lib')}
        assert summarize_beams(ex)['teacher_allowed']
        ex['cv']=[a]*20
        v=summarize_beams(ex)
        assert not v['room'] and v['signal'] is None
        peak=analyze_beams(['a','b','c','d'],100,[1,0,1,1],[-1,-100,-100,-100],[True]*4)
        ex['cv']=[peak]*20
        v=summarize_beams(ex)
        assert v['room'] and not v['signal'] and not v['teacher_allowed']
        ex['cv']=[b]+[dict(a,edits=[1,1,1,1])]*20
        ex['cv'][0]=dict(b,edits=[2,2,2,0])
        assert summarize_beams(ex)['sources']['cv']['neff']==1
        sim=dict(en=[[3,0,1000]]*6,cv=[[3,0,1000]]*9)
        assert teacher_stats(sim)['passed'] and teacher_stats(sim)['delta_pp']==-.3
        sim['cv']=[[0,4,1000]]*10
        assert not teacher_stats(sim)['passed']

    def test_same_text_must_have_same_error_count(self):
        with self.assertRaises(AssertionError):
            analyze_beams(['x']*4,2,[1,0,1,1],[-1,-3,-5,-6],[True]*4)

    def test_accounting(self):
        r=json.loads((ROOT/'results'/'beams136.json').read_bytes())
        self.assertEqual(sum(t['n'] for t in r['sources'].values()),4608)
        self.assertEqual(r['matched'],5*8)
        self.assertAlmostEqual(sum(t['share'] for t in r['sources'].values()),1.)
        for k,t in r['sources'].items():
            self.assertEqual(sum(t['unique_hist']),t['n'])
            self.assertEqual(t['n']-t['unique_hist'][0],t['order_clips'])
            self.assertEqual(sum(t['cap_counts']),0)
            self.assertEqual(t['pairs'],sum(a*b for a,b in zip(t['unique_hist'],[0,1,3,6])))
            self.assertEqual(t['gap'],t['edits'][0]-t['edits'][-1])
            self.assertAlmostEqual(t['gap_pp'],100*t['gap']/t['den'])
            self.assertEqual(t['room'],100*t['gap']>=t['den'])
            self.assertAlmostEqual(t['fraction'],t['neff']/t['n'])
            self.assertTrue(t['has_better']<=t['gap'])
            np.testing.assert_allclose(t['pct'],100*np.asarray(t['edits'])/t['den'])
        x=r['sources']['en']
        self.assertEqual((x['den'],x['gap']),(10905,109))
        self.assertEqual(round(x['gap_pp'],2),1.0)
        self.assertFalse(x['room'])
        self.assertFalse(r['room'] or r['teacher_allowed'] or r['passed'])
        self.assertIsNone(r['teacher'])
        self.assertIsNone(r['signal'])
