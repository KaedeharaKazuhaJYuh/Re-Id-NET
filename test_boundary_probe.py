import unittest,numpy as np
from boundary_probe import boundary,metrics,summarize
from layer_probe import stats
from split_probe import split
class BoundaryTest(unittest.TestCase):
    def test_band(self):
        a,b=np.random.default_rng(29).integers(0,8,(2,100,80))
        o=np.argsort(-a,axis=1,kind='stable')
        y=np.argsort(-boundary(a,b),axis=1)
        for x,t,z in zip(o,b,y):
            keep=set(sorted(x[40:60],key=lambda j:(-t[j],j))[:10])
            self.assertEqual(list(z),list(x[:40])+[j for j in x[40:60] if j in keep]+[j for j in x[40:60] if j not in keep]+list(x[60:]))
    def test_metrics(self):
        a,b=np.random.default_rng(17).normal(size=(2,40,80))
        ids=(np.arange(40),np.zeros(40),np.arange(80)%40,np.ones(80))
        r,ap=stats(a,ids)
        m=metrics(a,ids)
        self.assertTrue(np.array_equal(r,m[:,0]))
        self.assertAlmostEqual(m[:,1].mean(),ap)
        arms=dict(stage3=m,mixed_lock1=metrics(split(a,b)[0],ids),pool_only=metrics(boundary(a,b,1,80),ids),band40_60=metrics(boundary(a,b),ids))
        z=summarize(dict.fromkeys(range(4),arms),100)
        self.assertEqual(z['pool_only']['r50_pp'],z['mixed_lock1']['r50_pp'])
        self.assertEqual(z['stage3']['map_pp'],[0,0,0])
