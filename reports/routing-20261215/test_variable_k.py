import unittest,itertools
from variable_k import *
from prcc_sweep import profile
class Variable(unittest.TestCase):
    def test_random(self):
        for n in range(1,8):
            for p in range(n+1):
                for m in range(n+1):
                    cases=list(itertools.combinations(range(n),m))
                    self.assertAlmostEqual(miss(n,p,m),sum(all(j>=p for j in c) for c in cases)/len(cases))
    def test_backfill(self):
        e=[set(range(20)) for _ in range(20)]
        for n in range(1,19):
            self.assertEqual(list(select(np.arange(20),n,1,e)),list(range(n)))
    def test_nested(self):
        rng=np.random.default_rng(42)
        g=np.arange(400)%15
        d=dict(gallery_ids=g,query_ids=np.arange(15))
        for ph in PH:
            d[ph]={key:rng.integers(0,100,size=(15,400)).astype(float) for key in ('equal','fusion','backbone')}
        d['clean']['equal'][:,:15]=np.eye(15)*100
        edges=nearest(rng.normal(size=(400,8)))
        z=audit(d,edges);json.dumps(z,allow_nan=False)
        for ph,vs in profile(d).items():
            for v in vs:
                row=z[ph]['rows'][KS.index(v['k'])]
                self.assertEqual((row['D'],row['pool_hits']),(v['D'],v['pool_hits']))
            for row in z[ph]['rows']:
                self.assertLessEqual(row['pool_hits'],row['oracle_hits'])
                self.assertLessEqual(row['oracle_hits'],row['window_hits'])
    def test_recovery(self):
        g=np.array([0,0,0,1,1,1])
        d=dict(gallery_ids=g,query_ids=np.array([0,1]))
        for ph in PH:
            a=np.array([[6,5,4,3,2,1],[6,5,4,3,2,1]])
            if ph=='clean':a[1,5]=10
            d[ph]=dict.fromkeys(('equal','fusion','backbone'),a)
        z=audit(d,{'fixed':[{1,2}]+[set() for _ in range(5)]},(2,3,4))
        self.assertEqual(z['rect']['entry_hist'],{4:1})
        self.assertEqual(z['rect']['rows'][0]['arms']['fixed']['gains'],1)
