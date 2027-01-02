from pathlib import Path
import json
import unittest
import numpy as np


def smooth(x):
    y = np.pad(x, [(0,0)]*(x.ndim-1)+[(1,0)], mode="reflect")
    return .25*(y[..., :-2:2]+2*y[..., 1:-1:2]+y[..., 2::2])


class FrontEnd(unittest.TestCase):
    def test_smoothing(self):
        x=np.zeros((3,8))
        x[0]=4
        x[1,1]=1
        x[2,6]=2
        self.assertEqual(smooth(x).tolist(), [[4]*4,[.5,.25,0,0],[0,0,0,1]])
        u = np.random.default_rng(131031).random((6,80,6000))
        y = np.pad(u, [(0,0),(0,0),(1,0)], mode="reflect")
        alt = .5*u[..., ::2]+.25*(y[..., :-2:2]+u[...,1::2])
        np.testing.assert_allclose(smooth(u), alt, rtol=0, atol=1.e-15)

    def test_public_metrics(self):
        root=Path(__file__).resolve().parents[1]/'results'
        r=json.loads((root/'power131.json').read_text('utf8'))
        before=json.loads((root/'memory127.json').read_text('utf8'))
        self.assertEqual(r["checked"], 2048)
        self.assertLessEqual(r["max_abs"], 2e-6)
        for lang,z in r["groups"].items():
            for key in ("q","f"):
                a=z[key]
                self.assertEqual(a["wrong"][0], before["groups"][lang][key]["wrong"][0])
                self.assertAlmostEqual(a["segment_ce"][0], before["groups"][lang][key]["segment_ce"][0])
                self.assertAlmostEqual(a["delta"][0], a["segment_ce"][1]-a["segment_ce"][0])
            self.assertAlmostEqual(z["interaction"],z["q"]["delta"][0]-z["f"]["delta"][0])
        e,t=(r["groups"][l]["q"] for l in ("en","zh"))
        ok=(e["delta"][0] <= -.005 and e["ci"][0][1]<0 and e["wrong"][1]<e["wrong"][0]
            and t["delta"][0]<=.002 and t["wrong"][1]<=t["wrong"][0])
        self.assertEqual(ok,r["passed"])
        self.assertFalse(ok)

    def test_phase_repeats_both_controls(self):
        root=Path(__file__).resolve().parents[1]/'results'
        a,b=[json.loads((root/f"{name}131.json").read_text('utf8')) for name in ('power','phase')]
        self.assertEqual(b['modes'],['raw','smoothed','right'])
        self.assertIsNone(b['passed'])
        for lang,v in b['groups'].items():
            for j,key in enumerate(('smoothed','right')):
                obs=v['effect'][key]
                for model in ('q','f'):
                    old=a['groups'][lang][model]
                    self.assertEqual(old['wrong'], v[model]['wrong'][:2])
                    for field in ('segment_ce','token_ce'):
                        np.testing.assert_allclose(old[field],v[model][field][:2],rtol=0,atol=1e-5)
                    means=v[model]['segment_ce']
                    self.assertAlmostEqual(obs['avg_'+model][0],means[j+1]-means[0])
                    self.assertGreaterEqual(obs['mad_'+model][0],abs(obs['avg_'+model][0]))
                self.assertAlmostEqual(obs['mad_q_minus_f'][0],obs['mad_q'][0]-obs['mad_f'][0])
                for value,lo,hi in obs.values():
                    self.assertTrue(np.isfinite([value,lo,hi]).all())
                    self.assertLessEqual(lo,hi)

    def test_phase_moments(self):
        root=Path(__file__).resolve().parents[1]/'results'
        a=json.loads((root/'phase131.json').read_text('utf8'))
        for v in a['groups'].values():
            f=v['features']
            self.assertEqual(f['whole']['raw']['cells'], v['segments']*3000*80)
            self.assertGreater(f['whole']['raw']['cells'],f['audio']['raw']['cells'])
            for scope in ('whole','audio'):
                self.assertEqual(f[scope]['raw']['rms'],0)
                for z in f[scope].values():
                    self.assertEqual(z['cells'],f[scope]['raw']['cells'])
                    self.assertEqual(z['cells']-z['edges'],v['segments']*80)
                    self.assertTrue(0<=z['floor']<=1)
                    self.assertGreaterEqual(z['rms'],abs(z['mean']))
